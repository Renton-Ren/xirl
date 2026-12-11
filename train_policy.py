# coding=utf-8
# Copyright 2025 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch script for training RL policies with pretrained reward models."""

import collections
import os.path as osp
from typing import Dict

from absl import app
from absl import flags
from absl import logging
from base_configs import validate_config
from configs.constants import MASK_BRANCHES
import gym
from ml_collections import config_dict
from ml_collections import config_flags
import numpy as np
from sac import agent
import torch
from torchkit import CheckpointManager
from torchkit import experiment
from torchkit import Logger
from tqdm.auto import tqdm
import utils

# pylint: disable=logging-fstring-interpolation

FLAGS = flags.FLAGS

flags.DEFINE_string("experiment_name", None, "Experiment name.")
flags.DEFINE_string("env_name", None, "The environment name.")
flags.DEFINE_enum("task", "assembly", ["assembly", "handover"], "Task branch.")
flags.DEFINE_enum(
    "Obs",
    "r3m",
    ["lowdim", "r3m"],
    "Observation branch (experiment name key: Obs).",
)
flags.DEFINE_enum(
    "ObsMask",
    "Masked",
    MASK_BRANCHES,
    "Masking mode for R3M image observations (experiment name key: ObsMask).",
)
flags.DEFINE_enum(
    "RewardImg",
    "Masked",
    MASK_BRANCHES,
    "Masking mode for rendered learned-reward images (experiment name key: RewardImg).",
)
flags.DEFINE_enum(
    "reward_shaping",
    "default",
    ["default", "true", "false"],
    "Override robosuite reward shaping.",
)
flags.DEFINE_float("success_bonus", 1.0, "Success bonus for learned reward replay buffer.")
flags.DEFINE_float(
    "dropped_after_mutual_grasp_bonus",
    -30.0,
    "Dropped-after-mutual-grasp bonus for learned reward replay buffer.",
)
flags.DEFINE_integer("seed", 0, "RNG seed.")
flags.DEFINE_string("device", "cuda:0", "The compute device.")
flags.DEFINE_boolean("resume", False, "Resume experiment from last checkpoint.")


config_flags.DEFINE_config_file(
    "config",
    "base_configs/rl.py",
    "File path to the training hyperparameter configuration.",
)


def evaluate(
    policy,
    env,
    num_episodes,
):
  """Evaluate the policy and dump rollout videos to disk."""
  policy.eval()
  stats = collections.defaultdict(list)
  for _ in range(num_episodes):
    observation, done = env.reset(), False
    # =======================================
    episode_mutual_grasp = 0.0
    episode_success = 0.0
    # =======================================
    while not done:
      action = policy.act(observation, sample=False)
      # use the actor net(act) to make the actions
      observation, _, done, info = env.step(action)
      # if we only care about whether it success or not, then leave the reward as _

    # --- PASTE THIS BLOCK HERE ---
      if info.get("mutual_grasp", 0.0) > 0.5:
        episode_mutual_grasp = 1.0
      if info.get("success", 0.0) > 0.5:
        episode_success = 1.0
    stats["mutual_grasp"].append(episode_mutual_grasp)
    stats["success"].append(episode_success)
    # -----------------------------

    for k, v in info["episode"].items():
      stats[k].append(v)
    if "eval_score" in info:
      stats["eval_score"].append(info["eval_score"])
  for k, v in stats.items():
    stats[k] = np.mean(v)
  return stats
  # stats{} contains the contents of the episode here


@experiment.pdb_fallback
def main(_):
  # Make sure we have a valid config that inherits all the keys defined in the
  # base config.
  validate_config(FLAGS.config, mode="rl")

  config = FLAGS.config
  exp_dir = osp.join(
      config.save_dir,
      FLAGS.experiment_name,
      str(FLAGS.seed),
  )
  utils.setup_experiment(exp_dir, config, FLAGS.resume)

  # Setup compute device.
  if torch.cuda.is_available():
    device = torch.device(FLAGS.device)
  else:
    logging.info("No GPU device found. Falling back to CPU.")
    device = torch.device("cpu")
  logging.info("Using device: %s", device)

  # Set RNG seeds.
  if FLAGS.seed is not None:
    logging.info("RL experiment seed: %d", FLAGS.seed)
    experiment.seed_rngs(FLAGS.seed)
    experiment.set_cudnn(config.cudnn_deterministic, config.cudnn_benchmark)
  else:
    logging.info("No RNG seed has been set for this RL experiment.")

  reward_shaping = None
  if FLAGS.reward_shaping != "default":
    reward_shaping = FLAGS.reward_shaping == "true"

  # Load env.
  env = utils.make_env(
      FLAGS.env_name,
      FLAGS.seed,
      action_repeat=config.action_repeat,
      frame_stack=config.frame_stack,
      task=FLAGS.task,
      obs=FLAGS.Obs,
      obs_mask=FLAGS.ObsMask,
      reward_shaping=reward_shaping,
  )
  eval_env = utils.make_env(
      FLAGS.env_name,
      FLAGS.seed + 42,
      action_repeat=config.action_repeat,
      frame_stack=config.frame_stack,
      save_dir=osp.join(exp_dir, "video", "eval"),
      task=FLAGS.task,
      obs=FLAGS.Obs,
      obs_mask=FLAGS.ObsMask,
      reward_shaping=reward_shaping,
      # the results of evaluation are saved as videos
  )
  obs = env.reset()

  if isinstance(obs, np.ndarray):
      print("shape:", obs.shape)
  elif isinstance(obs, dict):
      print("keys:", list(obs.keys()))
  else:
      print("value:", obs)

  # Dynamically set observation and action space values.
  config.sac.obs_dim = env.observation_space.shape[0]
  config.sac.action_dim = env.action_space.shape[0]
  config.sac.action_range = [
      float(env.action_space.low.min()),
      float(env.action_space.high.max()),
  ]

  # Resave the config since the dynamic values have been updated at this point
  # and make it immutable for safety :)
  utils.dump_config(exp_dir, config)
  config = config_dict.FrozenConfigDict(config)

  policy = agent.SAC(device, config.sac)

  buffer = utils.make_buffer(
      env,
      device,
      config,
      task=FLAGS.task,
      success_bonus=FLAGS.success_bonus,
      dropped_after_mutual_grasp_bonus=FLAGS.dropped_after_mutual_grasp_bonus,
  )
  # buffer is a class

  # Create checkpoint manager.
  # save all the model params and optimizers
  checkpoint_dir = osp.join(exp_dir, "checkpoints")
  checkpoint_manager = CheckpointManager(
      checkpoint_dir,
      policy=policy,
      max_to_keep=1000,
      **policy.optim_dict(),
  )

  logger = Logger(osp.join(exp_dir, "tb"), FLAGS.resume)

  try:

    start = checkpoint_manager.restore_or_initialize()
    observation, done = env.reset(), False
    train_mutual_grasp = 0.0
    train_dropped_after_mutual_grasp = 0.0
    for i in tqdm(range(start, config.num_train_steps), initial=start):
      if i < config.num_seed_steps:
        action = env.action_space.sample()
        # during the warm-up period, stochastic actions to fill the replay buffer
      else:
        policy.eval()
        action = policy.act(observation, sample=True)
        # act by leveraging the policy
      next_observation, reward, done, info = env.step(action)
      # =========================================
      if info.get("mutual_grasp", 0.0) > 0.5:
        train_mutual_grasp = 1.0
      if FLAGS.task == "assembly" and info.get("dropped_after_mutual_grasp", 0.0) > 0.5:
        train_dropped_after_mutual_grasp = 1.0
      # =========================================

      if not done or "TimeLimit.truncated" in info:
        # reach the limitation of the max step but didn't success
        mask = 1.0
      else:
        # terminate the process bcz of success or failure
        mask = 0.0

      if not config.reward_wrapper.pretrained_path:
        utils.insert_transition(
            buffer,
            FLAGS.task,
            observation,
            action,
            reward,
            next_observation,
            mask,
        )
        #buffer.insert(observation, policy.act(observation, sample=True), reward, next_observation, mask)
      else:
        # 1. Get the resolution from your config (assuming config has this structure)
        res_hw = config.reward_wrapper.resolution
        # 2. Extract valid IDs using the env's internal simulator.
        valid_ids = utils.get_safe_mask_ids(
            env.unwrapped.sim,
            task=FLAGS.task,
            mask=FLAGS.RewardImg,
        )
        # 3. Extract Success Signal & dropped after mutual grasp signal
        is_success = float(info.get("success", 0.0))
        is_dropped_after_mutual_grasp = float(info.get("dropped_after_mutual_grasp", 0.0))

        utils.insert_transition(
            buffer,
            FLAGS.task,
            observation,
            action,
            reward,
            next_observation,
            mask,
            pixels=utils.render_masked_observation(env, valid_ids, res_hw),
            success=is_success, # Pass the success flag here
            dropped_after_mutual_grasp=is_dropped_after_mutual_grasp
        )
        # if use some self-reward-learning pretrained models instead of simple reward funcs, 
        # u need to render the robotenv first then transfer the rendering env into embeddings 
        # before using the observed embeddings in the sac
      observation = next_observation

      if done:
        # ==============
        logger.log_scalar(train_mutual_grasp, info["total"]["timesteps"], "mutual_grasp", "training")
        if FLAGS.task == "assembly":
          logger.log_scalar(
              train_dropped_after_mutual_grasp,
              info["total"]["timesteps"],
              "dropped_after_mutual_grasp",
              "training",
          )
        if "success" in info:
          logger.log_scalar(info["success"], info["total"]["timesteps"], "success", "training")
        # =====================
        observation, done = env.reset(), False
        #======================
        train_mutual_grasp = 0.0
        train_dropped_after_mutual_grasp = 0.0
        # ======================
        for k, v in info["episode"].items():
          logger.log_scalar(v, info["total"]["timesteps"], k, "training")

      # start to sampling the buffers to train and update the params
      if i >= config.num_seed_steps and len(buffer) >= config.sac.batch_size:
        policy.train()
        train_info = policy.update(buffer, i)

        if (i + 1) % config.log_frequency == 0:
          # save and show the curves in Tensorboard
          for k, v in train_info.items():
            logger.log_scalar(v, info["total"]["timesteps"], k, "training")
          logger.flush()

      if (i + 1) % config.eval_frequency == 0:
        # evaluate the policy from time to time
        eval_stats = evaluate(policy, eval_env, config.num_eval_episodes)
        for k, v in eval_stats.items():
          logger.log_scalar(
              v,
              info["total"]["timesteps"],
              f"average_{k}s",
              "evaluation",
          )
        logger.flush()
        # also show the evals in Tensorboard

      if (i + 1) % config.checkpoint_frequency == 0:
        # save the checkpoints from time to time
        checkpoint_manager.save(i)

  except KeyboardInterrupt:
    print("Caught keyboard interrupt. Saving before quitting.")

  finally:
    checkpoint_manager.save(i)  # pylint: disable=undefined-loop-variable
    logger.close()


if __name__ == "__main__":
  flags.mark_flag_as_required("experiment_name")
  flags.mark_flag_as_required("env_name")
  app.run(main)
