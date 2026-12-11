# coding=utf-8
# Copyright 2025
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

"""Pretraining script for the assembly dataset."""

import os.path as osp
import subprocess
from absl import app, flags, logging
from configs.constants import VIS_ENC_BRANCHES
from configs.constants import resolve_pretrain_root_dir
from torchkit.experiment import string_from_kwargs, unique_id
import yaml

# pylint: disable=logging-fstring-interpolation

# Directory containing this script (xirl/). Subprocesses must run from here so
# they find pretrain.py, compute_goal_embedding.py, and config/data paths.
_CURRENT_DIR = osp.dirname(osp.abspath(__file__))
_DATA_ROOT = osp.join(_CURRENT_DIR, "datasets/mydata/assembly")
_TASK = "assembly"

# Mapping from pretraining algorithm to config file.
ALGO_TO_CONFIG = {
    "xirl": "configs/robosuite/pretraining/tcc.py",
    "lifs": "configs/robosuite/pretraining/lifs.py",
    "tcn": "configs/robosuite/pretraining/tcn.py",
    "goal_classifier": "configs/robosuite/pretraining/classifier.py",
    "raw_imagenet": "configs/robosuite/pretraining/imagenet.py",
}

# We want to pretrain on the entire dataset.
MAX_DEMONSTRATIONS = -1
FLAGS = flags.FLAGS

flags.DEFINE_enum(
    "algo",
    None,
    ["xirl", "lifs", "tcn", "goal_classifier", "raw_imagenet"],
    "The pretraining algorithm to use.",
)
flags.DEFINE_enum(
    "VisEnc",
    "MaskedDr",
    VIS_ENC_BRANCHES,
    "Visual encoder branch; selects the pretrain_runs parent directory.",
)
flags.DEFINE_bool(
    "unique_name",
    False,
    "Whether to append a unique ID to the experiment name.",
)
flags.DEFINE_string(
    "pretrain_dir",
    None,
    "Override pretrain root directory. Default: derived from --VisEnc.",
)
flags.DEFINE_string(
    "data_root",
    _DATA_ROOT,
    "Root directory of the assembly dataset.",
)
flags.DEFINE_bool(
    "dry_run",
    False,
    "Print resolved experiment name and paths, then exit without training.",
)


def main(_):
  pretrain_dir = resolve_pretrain_root_dir(
      FLAGS.VisEnc,
      FLAGS.data_root,
      pretrain_dir_override=FLAGS.pretrain_dir,
  )

  kwargs = {
      "dataset": _TASK,
      "algo": FLAGS.algo,
      "VisEnc": FLAGS.VisEnc,
  }
  if FLAGS.unique_name:
    kwargs["uid"] = unique_id()
  name_kwargs = {k: v for k, v in kwargs.items() if k != "VisEnc"}
  experiment_name = string_from_kwargs(**name_kwargs)
  exp_path = osp.join(pretrain_dir, experiment_name)

  logging.info("VisEnc: %s", FLAGS.VisEnc)
  logging.info("Experiment name: %s", experiment_name)
  logging.info("Pretrain dir: %s", pretrain_dir)
  logging.info("Experiment path: %s", exp_path)
  if FLAGS.dry_run:
    return

  pretrain_command = [
      "python",
      "pretrain.py",
      "--experiment_name",
      experiment_name,
      "--config",
      f"{ALGO_TO_CONFIG[FLAGS.algo]}",
      "--config.data.max_vids_per_class",
      f"{MAX_DEMONSTRATIONS}",
      "--config.data.root",
      FLAGS.data_root,
      "--config.root_dir",
      pretrain_dir,
  ]
  if FLAGS.algo == "raw_imagenet":
    pretrain_command.append("--raw_imagenet")
  subprocess.run(pretrain_command, check=True, cwd=_CURRENT_DIR)

  if FLAGS.algo != "goal_classifier":
    subprocess.run(
        [
            "python",
            "compute_goal_embedding.py",
            "--experiment_path",
            exp_path,
        ],
        check=True,
        cwd=_CURRENT_DIR,
    )

  with open(osp.join(exp_path, "metadata.yaml"), "w") as fp:
    yaml.dump(kwargs, fp)


if __name__ == "__main__":
  flags.mark_flag_as_required("algo")
  app.run(main)
