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

"""Train an assembly policy with the sparse environment reward."""

import os.path as osp
import subprocess

from absl import app
from absl import flags
from absl import logging
from configs.constants import ENV_REWARD_BRANCHES
from configs.constants import MASK_BRANCHES
from configs.constants import OBSERVATION_BRANCHES
from configs.constants import RL_CONFIG_OVERRIDES
from configs.constants import RL_CONFIGS
from configs.constants import REWARD_BRANCH_SETTINGS
from configs.constants import TASK_ENV_NAMES
from configs.constants import TASK_SAVE_DIRS
from torchkit.experiment import string_from_kwargs
from torchkit.experiment import unique_id

# pylint: disable=logging-fstring-interpolation

FLAGS = flags.FLAGS
_CURRENT_DIR = osp.dirname(osp.abspath(__file__))
_TASK = "assembly"
_REWARD_BRANCH = "env"

flags.DEFINE_list("seeds", [0, 5], "List specifying the range of seeds to run.")
flags.DEFINE_enum(
    "Reward",
    "SparseRew",
    ENV_REWARD_BRANCHES[_TASK],
    "Environment reward mode (experiment name key: Reward).",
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
  env_name = TASK_ENV_NAMES[_TASK]
  reward_settings = REWARD_BRANCH_SETTINGS[FLAGS.Reward]

  name_kwargs = {
      "EnvName": env_name,
      "Reward": FLAGS.Reward,
      "Obs": FLAGS.Obs,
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
            "--reward_shaping",
            f"{str(reward_settings['reward_shaping']).lower()}",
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
