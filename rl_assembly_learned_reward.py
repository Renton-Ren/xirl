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

"""Train an assembly policy with a learned reward."""

import os
import os.path as osp
import subprocess

from absl import app
from absl import flags
from absl import logging
from configs.constants import LEARNED_REWARD_BRANCHES
from configs.constants import MASK_BRANCHES
from configs.constants import OBSERVATION_BRANCHES
from configs.constants import RL_CONFIG_OVERRIDES
from configs.constants import RL_CONFIGS
from configs.constants import REWARD_BRANCH_SETTINGS
from configs.constants import TASK_ENV_NAMES
from configs.constants import TASK_SAVE_DIRS
from configs.constants import VIS_ENC_BRANCHES
from configs.constants import resolve_pretrained_path_and_vis_enc
from torchkit.experiment import string_from_kwargs
from torchkit.experiment import unique_id
import yaml

# pylint: disable=logging-fstring-interpolation

FLAGS = flags.FLAGS
_CURRENT_DIR = osp.dirname(osp.abspath(__file__))
_TASK = "assembly"
_REWARD_BRANCH = "learned"

flags.DEFINE_string(
    "pretrained_path",
    None,
    "Path to pretraining experiment. Optional if --VisEnc is set.",
)
flags.DEFINE_list("seeds", [0, 5], "List specifying the range of seeds to run.")
flags.DEFINE_enum(
    "Reward",
    "LearnedWSparseRew",
    LEARNED_REWARD_BRANCHES,
    "Learned reward mode (experiment name key: Reward).",
)
flags.DEFINE_enum(
    "Obs",
    "r3m",
    OBSERVATION_BRANCHES,
    "Observation branch (experiment name key: Obs).",
)
flags.DEFINE_enum(
    "ObsMask",
    "Masked",
    MASK_BRANCHES,
    "R3M observation masking branch (experiment name key: ObsMask).",
)
flags.DEFINE_enum(
    "RewardImg",
    "Masked",
    MASK_BRANCHES,
    "Learned reward image masking branch (experiment name key: RewardImg).",
)
flags.DEFINE_enum(
    "VisEnc",
    "auto",
    ("auto",) + VIS_ENC_BRANCHES,
    "Pretrained visual encoder branch (experiment name key: VisEnc). "
    "Use 'auto' to infer from --pretrained_path, or set MaskedDr/RawDr to "
    "use the default pretrain path for this task.",
)
flags.DEFINE_string("device", "cuda:0", "The compute device.")
flags.DEFINE_bool("unique_name", False,
                  "Whether to append a unique ID to the experiment name.")


def _config_override_args(overrides):
  args = []
  for key, value in overrides.items():
    if isinstance(value, bool):
      value = str(value).lower()
    args.extend([f"--config.{key}", f"{value}"])
  return args


def main(_):
  pretrained_path, vis_enc = resolve_pretrained_path_and_vis_enc(
      _TASK,
      pretrained_path=FLAGS.pretrained_path,
      vis_enc=FLAGS.VisEnc,
      repo_root=_CURRENT_DIR,
  )
  logging.info("Using pretrained_path=%s", pretrained_path)
  logging.info("Using VisEnc=%s", vis_enc)

  with open(os.path.join(pretrained_path, "metadata.yaml"), "r") as fp:
    kwargs = yaml.load(fp, Loader=yaml.FullLoader)

  if kwargs["algo"] == "goal_classifier":
    reward_type = "goal_classifier"
  else:
    reward_type = "distance_to_goal"

  env_name = TASK_ENV_NAMES[_TASK]
  reward_settings = REWARD_BRANCH_SETTINGS[FLAGS.Reward]

  name_kwargs = {
      "EnvName": env_name,
      "Reward": FLAGS.Reward,
      "VisEnc": vis_enc,
      "Obs": FLAGS.Obs,
      "RewardImg": FLAGS.RewardImg,
  }
  if FLAGS.Obs == "r3m":
    name_kwargs["ObsMask"] = FLAGS.ObsMask
  if FLAGS.unique_name:
    name_kwargs["uid"] = unique_id()
  experiment_name = string_from_kwargs(**name_kwargs)
  logging.info("Experiment name: %s", experiment_name)

  procs = []
  for seed in range(*list(map(int, FLAGS.seeds))):
    procs.append(
        subprocess.Popen([  # pylint: disable=consider-using-with
            "python",
            "train_policy.py",
            "--experiment_name",
            experiment_name,
            "--env_name",
            f"{env_name}",
            "--config",
            f"{RL_CONFIGS[_TASK][_REWARD_BRANCH]}",
            *_config_override_args(
                RL_CONFIG_OVERRIDES[_TASK][_REWARD_BRANCH][FLAGS.Obs]),
            "--task",
            f"{_TASK}",
            "--Obs",
            f"{FLAGS.Obs}",
            *(["--ObsMask", f"{FLAGS.ObsMask}"] if FLAGS.Obs == "r3m" else []),
            "--RewardImg",
            f"{FLAGS.RewardImg}",
            "--reward_shaping",
            f"{str(reward_settings['reward_shaping']).lower()}",
            "--success_bonus",
            f"{reward_settings['success_bonus']}",
            "--dropped_after_mutual_grasp_bonus",
            f"{reward_settings['dropped_after_mutual_grasp_bonus']}",
            "--config.reward_wrapper.pretrained_path",
            f"{pretrained_path}",
            "--config.reward_wrapper.type",
            f"{reward_type}",
            "--config.save_dir",
            f"{osp.join(_CURRENT_DIR, *TASK_SAVE_DIRS[_TASK])}",
            "--seed",
            f"{seed}",
            "--device",
            f"{FLAGS.device}",
        ]))

  for p in procs:
    p.wait()


if __name__ == "__main__":
  app.run(main)
