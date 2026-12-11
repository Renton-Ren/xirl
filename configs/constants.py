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

"""Robosuite task constants used by RL launchers and environment utilities."""

import os
import os.path as osp

_XIRL_ROOT = osp.abspath(osp.join(osp.dirname(__file__), ".."))

TASKS = ("assembly", "handover")
OBSERVATION_BRANCHES = ("lowdim", "r3m")
MASK_BRANCHES = ("Masked", "Raw")
VIS_ENC_BRANCHES = ("MaskedDr", "RawDr")

VIS_ENC_PRETRAIN_DIR_NAMES = {
    "MaskedDr": "pretrain_runs_MaskedDr",
    "RawDr": "pretrain_runs_RawDr",
}


def resolve_pretrain_root_dir(
    vis_enc,
    data_root,
    pretrain_dir_override=None,
):
  """Return the directory that stores pretrain runs for a VisEnc branch."""
  if pretrain_dir_override is not None:
    return pretrain_dir_override
  if vis_enc not in VIS_ENC_PRETRAIN_DIR_NAMES:
    raise ValueError(
        f"Unsupported VisEnc: {vis_enc}. Expected one of {VIS_ENC_BRANCHES}.")
  return osp.join(data_root, VIS_ENC_PRETRAIN_DIR_NAMES[vis_enc])


def vis_enc_label_from_pretrain_path(pretrain_path):
    """Map a pretrain run folder to VisEnc experiment-name label."""
    path_lower = pretrain_path.lower()
    if "rawdr" in path_lower:
        return "RawDr"
    if "maskeddr" in path_lower:
        return "MaskedDr"
    raise ValueError(
        f"Could not infer VisEnc from pretrain path: {pretrain_path}. "
        "Expected path to contain 'pretrain_runs_RawDr' or 'pretrain_runs_MaskedDr'.")


def pretrain_path_from_vis_enc(task, vis_enc, repo_root=None, algo="xirl"):
  """Default pretraining experiment path for a task and VisEnc branch."""
  if task not in TASKS:
    raise ValueError(f"Unsupported task: {task}")
  if vis_enc not in VIS_ENC_PRETRAIN_DIR_NAMES:
    raise ValueError(
        f"Unsupported VisEnc: {vis_enc}. Expected one of {VIS_ENC_BRANCHES}.")

  root = repo_root or _XIRL_ROOT
  pretrain_dir = VIS_ENC_PRETRAIN_DIR_NAMES[vis_enc]
  dataset_name = f"dataset={task}_algo={algo}"
  path = osp.join(root, "datasets", "mydata", task, pretrain_dir, dataset_name)
  if not osp.isdir(path):
    raise FileNotFoundError(
        f"No pretraining run found at {path}. "
        f"Run pretraining for task={task} with VisEnc={vis_enc} first.")
  return path


def resolve_pretrained_path_and_vis_enc(
    task,
    pretrained_path=None,
    vis_enc="auto",
    repo_root=None,
):
  """Resolve (--pretrained_path, --VisEnc); at least one must be set.

  - VisEnc only: use the default pretrain path for that branch.
  - pretrained_path only (VisEnc=auto): infer VisEnc from the path.
  - Both: VisEnc must match the path.
  """
  if pretrained_path is None and vis_enc == "auto":
    raise ValueError(
        "Provide --VisEnc (MaskedDr or RawDr) or --pretrained_path.")

  if pretrained_path is None:
    path = pretrain_path_from_vis_enc(task, vis_enc, repo_root=repo_root)
    return path, vis_enc

  inferred = vis_enc_label_from_pretrain_path(pretrained_path)
  resolved_vis_enc = inferred if vis_enc == "auto" else vis_enc
  if resolved_vis_enc != inferred:
    raise ValueError(
        f"--VisEnc={resolved_vis_enc} does not match --pretrained_path "
        f"(expected {inferred} for {pretrained_path}).")
  return pretrained_path, resolved_vis_enc


LEARNED_REWARD_BRANCHES = ("LearnedRew", "LearnedWSparseRew")
ENV_REWARD_BRANCHES = {
    "assembly": ("SparseRew",),
    "handover": ("SparseRew", "EnvRew"),
}

TASK_ENV_NAMES = {
    "assembly": "TwoArmAssembly",
    "handover": "TwoArmHandover",
}

TASK_SAVE_DIRS = {
    "assembly": ("datasets", "mydata", "assembly", "rl_runs"),
    "handover": ("datasets", "mydata", "handover", "rl_runs"),
}

RL_CONFIGS = {
    "assembly": {
        "learned": "configs/robosuite/rl/learned_reward.py",
        "env": "configs/robosuite/rl/env_reward.py",
    },
    "handover": {
        "learned": "configs/robosuite/rl/learned_reward.py",
        "env": "configs/robosuite/rl/env_reward.py",
    },
}

RL_CONFIG_OVERRIDES = {
    "assembly": {
        "learned": {
            "lowdim": {
                "cudnn_deterministic": True,
                "num_train_steps": 5_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 5e-4,
                "sac.actor_lr": 5e-4,
                "sac.critic_lr": 1e-5,
                "sac.batch_size": 256,
                "sac.critic.hidden_dim": 256,
                "sac.actor.hidden_dim": 256,
            },
            "r3m": {
                "cudnn_deterministic": False,
                "num_train_steps": 5_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 1e-4,
                "sac.actor_lr": 1e-4,
                "sac.critic_lr": 1e-5,
                "sac.batch_size": 1024,
                "sac.critic.hidden_dim": 512,
                "sac.actor.hidden_dim": 512,
            },
        },
        "env": {
            "lowdim": {
                "cudnn_deterministic": False,
                "num_train_steps": 5_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 5e-4,
                "sac.actor_lr": 5e-4,
                "sac.critic_lr": 1e-5,
                "sac.batch_size": 256,
                "sac.critic.hidden_dim": 256,
                "sac.actor.hidden_dim": 256,
            },
            "r3m": {
                "cudnn_deterministic": False,
                "num_train_steps": 5_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 1e-4,
                "sac.actor_lr": 1e-4,
                "sac.critic_lr": 1e-5,
                "sac.batch_size": 1024,
                "sac.critic.hidden_dim": 512,
                "sac.actor.hidden_dim": 512,
            },
        },
    },
    "handover": {
        "learned": {
            "lowdim": {
                "cudnn_deterministic": True,
                "num_train_steps": 4_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 5e-4,
                "sac.actor_lr": 5e-4,
                "sac.critic_lr": 1e-5,
                "sac.batch_size": 256,
                "sac.critic.hidden_dim": 256,
                "sac.actor.hidden_dim": 256,
            },
            "r3m": {
                "cudnn_deterministic": False,
                "num_train_steps": 4_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 3e-4,
                "sac.actor_lr": 3e-4,
                "sac.critic_lr": 5e-5,
                "sac.batch_size": 1024,
                "sac.critic.hidden_dim": 512,
                "sac.actor.hidden_dim": 512,
            },
        },
        "env": {
            "lowdim": {
                "cudnn_deterministic": False,
                "num_train_steps": 4_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 5e-4,
                "sac.actor_lr": 5e-4,
                "sac.critic_lr": 1e-5,
                "sac.batch_size": 256,
                "sac.critic.hidden_dim": 256,
                "sac.actor.hidden_dim": 256,
            },
            "r3m": {
                "cudnn_deterministic": False,
                "num_train_steps": 4_000_000,
                "num_eval_episodes": 5,
                "eval_frequency": 100000,
                "sac.alpha_lr": 3e-4,
                "sac.actor_lr": 3e-4,
                "sac.critic_lr": 5e-5,
                "sac.batch_size": 1024,
                "sac.critic.hidden_dim": 512,
                "sac.actor.hidden_dim": 512,
            },
        },
    },
}

REWARD_BRANCH_SETTINGS = {
    "LearnedRew": {
        "label": "LearnedRew",
        "reward_shaping": False,
        "success_bonus": 0.0,
        "dropped_after_mutual_grasp_bonus": 0.0,
    },
    "LearnedWSparseRew": {
        "label": "LearnedWSparseRew",
        "reward_shaping": False,
        "success_bonus": 1.0,
        "dropped_after_mutual_grasp_bonus": -30.0,
    },
    "SparseRew": {
        "label": "SparseRew",
        "reward_shaping": False,
    },
    "EnvRew": {
        "label": "EnvRew",
        "reward_shaping": True,
    },
}

TASK_ENV_KWARGS = {
    "assembly": dict(
        env_name=TASK_ENV_NAMES["assembly"],
        robots=["XArm7Assembly", "XArm7Assembly"],
        initialization_noise={"magnitude": 0.0, "type": "gaussian"},
        hard_reset=False,
        horizon=100,
        reward_scale=1.0,
        reward_shaping=False,
        prehensile=False,
        has_renderer=False,
        frozen_arm0=False,
        control_freq=20,
        has_offscreen_renderer=True,
    ),
    "handover": dict(
        env_name=TASK_ENV_NAMES["handover"],
        robots=["XArm7Handover", "XArm7Handover"],
        initialization_noise={"magnitude": 0.0, "type": "gaussian"},
        hard_reset=False,
        horizon=400,
        reward_scale=1.0,
        prehensile=False,
        reward_shaping=False,
        has_renderer=False,
        frozen_arm0=False,
        control_freq=20,
        terminate_on_drop=False,
        has_offscreen_renderer=True,
    ),
}

OBJECT_MASK_RULES = {
    "assembly": {
        "keep": ["timber", "gripper", "finger_pad"],
        "ignore": ["table", "mount", "pedestal", "floor", "wall", "target", "controller"],
    },
    "handover": {
        "keep": ["link", "gripper", "finger", "hand", "shell", "visual", "Cube", "Object", "stick"],
        "ignore": ["table", "mount", "pedestal", "floor", "wall", "base"],
    },
}
