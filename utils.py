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

"""Useful methods shared by all scripts."""

import os
import pickle
import typing
from typing import Any, Dict, Optional
from absl import logging
from configs.constants import OBJECT_MASK_RULES, OBSERVATION_BRANCHES, TASK_ENV_KWARGS, TASKS
import gym
from gym.wrappers import RescaleAction, TransformObservation
import matplotlib.pyplot as plt
from ml_collections import config_dict
import numpy as np
import cv2
from sac import replay_buffer, wrappers
import torch
from torchkit import CheckpointManager
from torchkit.experiment import git_revision_hash
from xirl import common
import robosuite as suite
from robosuite.wrappers import GymWrapper
import yaml

# pylint: disable=logging-fstring-interpolation

ConfigDict = config_dict.ConfigDict
FrozenConfigDict = config_dict.FrozenConfigDict

# ========================================= #
# Experiment utils.
# ========================================= #


def setup_experiment(exp_dir, config, resume = False):
  """Initializes a pretraining or RL experiment."""
  #  If the experiment directory doesn't exist yet, creates it and dumps the
  # config dict as a yaml file and git hash as a text file.
  # If it exists already, raises a ValueError to prevent overwriting
  # unless resume is set to True.
  if os.path.exists(exp_dir):
    if not resume:
      raise ValueError(
          "Experiment already exists. Run with --resume to continue.")
    load_config_from_dir(exp_dir, config)
  else:
    os.makedirs(exp_dir)
    with open(os.path.join(exp_dir, "config.yaml"), "w") as fp:
      yaml.dump(ConfigDict.to_dict(config), fp)
    with open(os.path.join(exp_dir, "git_hash.txt"), "w") as fp:
      fp.write(git_revision_hash())


def load_config_from_dir(
    exp_dir,
    config = None,
):
  """Load experiment config."""
  with open(os.path.join(exp_dir, "config.yaml"), "r") as fp:
    cfg = yaml.load(fp, Loader=yaml.FullLoader)
  # Inplace update the config if one is provided.
  if config is not None:
    config.update(cfg)
    return
  return ConfigDict(cfg)


def dump_config(exp_dir, config):
  """Dump config to disk."""
  # Note: No need to explicitly delete the previous config file as "w" will
  # overwrite the file if it already exists.
  with open(os.path.join(exp_dir, "config.yaml"), "w") as fp:
    yaml.dump(ConfigDict.to_dict(config), fp)


def copy_config_and_replace(
    config,
    update_dict = None,
    freeze = False,
):
  """Makes a copy of a config and optionally updates its values."""
  # Using the ConfigDict constructor leaves the `FieldReferences` untouched
  # unlike `ConfigDict.copy_and_resolve_references`.
  new_config = ConfigDict(config)
  if update_dict is not None:
    new_config.update(update_dict)
  if freeze:
    return FrozenConfigDict(new_config)
  return new_config


def load_model_checkpoint(pretrained_path, device):
  """Load a pretrained model and optionally a precomputed goal embedding."""
  config = load_config_from_dir(pretrained_path)
  model = common.get_model(config)
  model.to(device).eval()
  checkpoint_dir = os.path.join(pretrained_path, "checkpoints")
  checkpoint_manager = CheckpointManager(checkpoint_dir, model=model)
  global_step = checkpoint_manager.restore_or_initialize()
  logging.info("Restored model from checkpoint %d.", global_step)
  return config, model


def save_pickle(experiment_path, arr, name):
  """Save an array as a pickle file."""
  filename = os.path.join(experiment_path, name)
  with open(filename, "wb") as fp:
    pickle.dump(arr, fp)
  logging.info("Saved %s to %s", name, filename)


def load_pickle(pretrained_path, name):
  """Load a pickled array."""
  filename = os.path.join(pretrained_path, name)
  with open(filename, "rb") as fp:
    arr = pickle.load(fp)
  logging.info("Successfully loaded %s from %s", name, filename)
  return arr


# ========================================= #
# RL utils.
# ========================================= #

def make_env(
    env_name,
    seed,
    save_dir = None,
    add_episode_monitor = True,
    action_repeat = 1,
    frame_stack = 1,
    task = "assembly",
    obs = "r3m",
    obs_mask = "Masked",
    reward_shaping = None,
):
  """Env factory with wrapping.

  Args:
    env_name: The name of the environment.
    seed: The RNG seed.
    save_dir: Specifiy a save directory to wrap with `VideoRecorder`.
    add_episode_monitor: Set to True to wrap with `EpisodeMonitor`.
    action_repeat: A value > 1 will wrap with `ActionRepeat`.
    frame_stack: A value > 1 will wrap with `FrameStack`.

  Returns:
    gym.Env object.
  """
  if task not in TASKS:
    raise ValueError(f"Unsupported task: {task}")
  if obs not in OBSERVATION_BRANCHES:
    raise ValueError(f"Unsupported observation branch: {obs}")

  env_kwargs = dict(TASK_ENV_KWARGS[task])
  env_kwargs["env_name"] = env_name
  if reward_shaping is not None:
    env_kwargs["reward_shaping"] = reward_shaping
  if obs == "lowdim":
    env_kwargs["use_camera_obs"] = False
    env_kwargs["use_object_obs"] = True

  # 2. Create Environment
  env = GymWrapper(suite.make(**env_kwargs))
  if obs == "r3m":
    env = wrappers.R3MEmbeddingWrapper(env, device="cuda", task=task, mask=obs_mask)

  env = TransformObservation(env, lambda obs: obs.astype(np.float32))
  env = wrappers.ResetObs0Only(env)
   
  # ResetObs0Only is for changing the return of the reset() in GymWrapper from (obs[], {}) to obs[]

  if add_episode_monitor:
    env = wrappers.EpisodeMonitor(env)
  if action_repeat > 1:
    env = wrappers.ActionRepeat(env, action_repeat)
  env = RescaleAction(env, -1.0, 1.0)
  if save_dir is not None:
    env = wrappers.VideoRecorder(env, save_dir=save_dir)
  if frame_stack > 1:
    env = wrappers.FrameStack(env, frame_stack)
  if hasattr(env, 'frozen_arm0') and env.frozen_arm0:
    env = wrappers.FrozenDOFWrapper(env)

  # Seed.
  # env.seed(seed)
  env.action_space.seed(seed)
  env.observation_space.seed(seed)

  return env


def wrap_learned_reward(env, config):
  """Wrap the environment with a learned reward wrapper.

  Args:
    env: A `gym.Env` to wrap with a `LearnedVisualRewardWrapper` wrapper.
    config: RL config dict, must inherit from base config defined in
      `configs/rl_default.py`.

  Returns:
    gym.Env object.
  """
  pretrained_path = config.reward_wrapper.pretrained_path
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model_config, model = load_model_checkpoint(pretrained_path, device)

  kwargs = {
      "env": env,
      "model": model,
      "device": device,
      "res_hw": model_config.data_augmentation.image_size,
  }

  if config.reward_wrapper.type == "goal_classifier":
    env = wrappers.GoalClassifierLearnedVisualReward(**kwargs)

  elif config.reward_wrapper.type == "distance_to_goal":
    kwargs["goal_emb"] = load_pickle(pretrained_path, "goal_emb.pkl")
    kwargs["distance_scale"] = load_pickle(pretrained_path,
                                           "distance_scale.pkl")
    env = wrappers.DistanceToGoalLearnedVisualReward(**kwargs)

  else:
    raise ValueError(
        f"{config.reward_wrapper.type} is not a valid reward wrapper.")

  return env


def make_buffer(
    env,
    device,
    config,
    task = "assembly",
    success_bonus = 1.0,
    dropped_after_mutual_grasp_bonus = -30.0,
):
  """Replay buffer factory.

  Args:
    env: A `gym.Env`.
    device: A `torch.device` object.
    config: RL config dict, must inherit from base config defined in
      `configs/rl_default.py`.

  Returns:
    ReplayBuffer.
  """

  kwargs = {
      "obs_shape": env.observation_space.shape,
      "action_shape": env.action_space.shape,
      "capacity": config.replay_buffer_capacity,
      "device": device,
  }

  pretrained_path = config.reward_wrapper.pretrained_path
  if not pretrained_path:
    return replay_buffer.ReplayBuffer(**kwargs)

  model_config, model = load_model_checkpoint(pretrained_path, device)
  kwargs["model"] = model
  kwargs["res_hw"] = model_config.data_augmentation.image_size
  kwargs["success_bonus"] = success_bonus
  kwargs["dropped_after_mutual_grasp_bonus"] = dropped_after_mutual_grasp_bonus

  if config.reward_wrapper.type == "goal_classifier":
    buffer = replay_buffer.ReplayBufferGoalClassifier(**kwargs)

  elif config.reward_wrapper.type == "distance_to_goal":
    kwargs["goal_emb"] = load_pickle(pretrained_path, "goal_emb.pkl")
    kwargs["distance_scale"] = load_pickle(pretrained_path,
                                           "distance_scale.pkl")
    buffer = replay_buffer.ReplayBufferDistanceToGoal(**kwargs)

  else:
    raise ValueError(
        f"{config.reward_wrapper.type} is not a valid reward wrapper.")

  return buffer


def insert_transition(
    buffer,
    task,
    observation,
    action,
    reward,
    next_observation,
    mask,
    pixels=None,
    success=0.0,
    dropped_after_mutual_grasp=0.0,
):
  """Insert a transition while hiding task-specific replay-buffer kwargs."""
  if pixels is None:
    buffer.insert(observation, action, reward, next_observation, mask)
    return

  kwargs = {"success": success}
  if task == "assembly":
    kwargs["dropped_after_mutual_grasp"] = dropped_after_mutual_grasp
  elif task != "handover":
    raise ValueError(f"Unsupported task: {task}")

  buffer.insert(
      observation,
      action,
      reward,
      next_observation,
      mask,
      pixels,
      **kwargs,
  )


# ========================================= #
# Misc. utils.
# ========================================= #


def plot_reward(rews):
  """Plot raw and cumulative rewards over an episode."""
  _, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
  axes[0].plot(rews)
  axes[0].set_xlabel("Timestep")
  axes[0].set_ylabel("Reward")
  axes[1].plot(np.cumsum(rews))
  axes[1].set_xlabel("Timestep")
  axes[1].set_ylabel("Cumulative Reward")
  for ax in axes:
    ax.grid(visible=True, which="major", linestyle="-")
    ax.grid(visible=True, which="minor", linestyle="-", alpha=0.2)
  plt.minorticks_on()
  plt.show()


# ========================================= #
# Robosuite Masking Utils
# ========================================= #

def get_safe_mask_ids(sim, task="assembly", mask="Masked"):
    """Return segmentation geom IDs for raw or task-specific object masking."""
    if mask == "Raw":
        return list(range(sim.model.ngeom))
    if mask != "Masked":
        raise ValueError(f"Unsupported masking branch: {mask}")
    if task not in OBJECT_MASK_RULES:
        raise ValueError(f"Unsupported task: {task}")

    rules = OBJECT_MASK_RULES[task]
    valid_ids = []
    for i, name in enumerate(sim.model.geom_names):
        is_target = any(k in name for k in rules["keep"])
        is_garbage = any(k in name for k in rules["ignore"])
        if is_target and not is_garbage:
            valid_ids.append(i)
    return valid_ids

def render_masked_observation(env, mask_ids, target_res=(112, 112)):
    """
    Universal function to grab a frame, mask it, and resize it.
    Uses manual sim.render() to work even if use_camera_obs=False.
    """
    # Force physics update
    env.unwrapped.sim.forward()
    
    # 1. Manually Render RGB and Segmentation
    # We hardcode 640x480 to match your utils.py config
    img = env.unwrapped.sim.render(camera_name="agentview", width=640, height=480, depth=False)
    seg = env.unwrapped.sim.render(camera_name="agentview", width=640, height=480, depth=False, segmentation=True)

    img = np.flipud(img)  # <--- FLIPS IMAGE UPRIGHT
    seg = np.flipud(seg)  # <--- FLIPS MASK UPRIGHT
    # 3. Process Segmentation to get Geom IDs
    # MuJoCo returns (H, W, 2). Channel 1 is usually the Geom ID.
    if seg.ndim == 3 and seg.shape[-1] == 2:
        seg = seg[..., 1]  # Take the Geom ID channel
    elif seg.ndim == 3 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    
    # Ensure seg is 3D for broadcasting: (H, W) -> (H, W, 1)
    if seg.ndim == 2:
        seg = seg[..., None]

    # 4. Masking
    mask = np.isin(seg, mask_ids)
    mask_3d = np.repeat(mask, 3, axis=-1)
    masked_img = np.where(mask_3d, img, 0)
    final_img = cv2.resize(masked_img, target_res, interpolation=cv2.INTER_AREA)

    return final_img