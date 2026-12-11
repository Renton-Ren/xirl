import os
import glob
import argparse
import yaml
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import sys
import logging
import time
import warnings

# -----------------------------------------------------------------------------
# 1) tqdm import (terminal stable)
# -----------------------------------------------------------------------------
try:
    from tqdm import tqdm
except ImportError:
    print("tqdm not installed. Please run: pip install tqdm")
    sys.exit(1)

# -----------------------------------------------------------------------------
# 2) Keep progress bar at bottom even if lots of prints/warnings happen
#    by routing stdout/stderr/warnings/logging through tqdm.write().
# -----------------------------------------------------------------------------
class TqdmStream:
    """
    File-like stream that routes writes through tqdm.write(),
    so arbitrary prints don't break the progress bar layout.
    """
    def __init__(self, original_stream, tqdm_file=None):
        self.original_stream = original_stream
        self.tqdm_file = tqdm_file if tqdm_file is not None else original_stream

    def write(self, buf):
        if not buf:
            return
        # tqdm.write is line-based; split to avoid partial-bar corruption
        for line in buf.splitlines():
            if line.strip():
                tqdm.write(line, file=self.tqdm_file)

    def flush(self):
        try:
            self.original_stream.flush()
        except Exception:
            pass

    def isatty(self):
        try:
            return self.original_stream.isatty()
        except Exception:
            return False

    def fileno(self):
        try:
            return self.original_stream.fileno()
        except Exception:
            raise OSError("No fileno")

_REAL_STDOUT = sys.stdout
_REAL_STDERR = sys.stderr

# Route stdout/stderr through tqdm.write
sys.stdout = TqdmStream(_REAL_STDOUT, tqdm_file=_REAL_STDOUT)
sys.stderr = TqdmStream(_REAL_STDERR, tqdm_file=_REAL_STDERR)

# Make Python warnings go through tqdm.write too
def _tqdm_showwarning(message, category, filename, lineno, file=None, line=None):
    txt = warnings.formatwarning(message, category, filename, lineno, line)
    tqdm.write(txt.rstrip("\n"), file=_REAL_STDERR)
warnings.showwarning = _tqdm_showwarning

# Make logging go through tqdm.write
class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg, file=_REAL_STDERR)
        except Exception:
            pass

root_logger = logging.getLogger()
root_logger.handlers = []
root_logger.addHandler(TqdmLoggingHandler())
root_logger.setLevel(logging.WARNING)

# If robosuite uses logging, this helps a bit (but we don't rely on it)
logging.getLogger("robosuite").setLevel(logging.ERROR)

# -----------------------------------------------------------------------------
# Project-specific imports
# -----------------------------------------------------------------------------
import utils
from sac import agent
from configs.constants import MASK_BRANCHES
from configs.constants import OBSERVATION_BRANCHES
from configs.constants import REWARD_BRANCH_SETTINGS
from configs.constants import TASK_ENV_KWARGS
from configs.constants import TASK_ENV_NAMES
from configs.robosuite.rl import env_reward


def _parse_key_value_experiment_name(name):
    """Parse experiment folder names like EnvName=TwoArmHandover_Obs=r3m_ObsMask=Masked."""
    settings = {}
    for part in name.split("_"):
        if "=" in part:
            key, value = part.split("=", 1)
            settings[key] = value
    return settings


def _infer_task_from_path(exp_dir):
    path_parts = os.path.normpath(exp_dir).split(os.sep)
    for task_name in TASK_ENV_NAMES:
        if task_name in path_parts:
            return task_name, TASK_ENV_NAMES[task_name]
    return None, None


def parse_experiment_settings(exp_dir, saved_cfg=None):
    """Infer rollout settings from exp_dir layout, folder name, and saved config.yaml."""
    exp_dir = os.path.normpath(exp_dir)
    seed = int(os.path.basename(exp_dir))
    exp_name = os.path.basename(os.path.dirname(exp_dir))
    kv = _parse_key_value_experiment_name(exp_name)

    if saved_cfg is None:
        config_path = os.path.join(exp_dir, "config.yaml")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                saved_cfg = yaml.load(f, Loader=yaml.FullLoader)

    env_name = kv.get("EnvName")
    task = None
    if env_name:
        for task_name, task_env_name in TASK_ENV_NAMES.items():
            if task_env_name == env_name:
                task = task_name
                break

    if task is None:
        task, env_name = _infer_task_from_path(exp_dir)

    if task is None and isinstance(saved_cfg, dict):
        save_dir = saved_cfg.get("save_dir", "")
        task, env_name = _infer_task_from_path(save_dir)

    if task is None or env_name is None:
        raise ValueError(
            f"Could not infer task/env from experiment path: {exp_dir}. "
            f"Expected folder name to contain EnvName=..., path to include assembly/handover, "
            f"or config.yaml save_dir to include assembly/handover."
        )

    obs = kv.get("Obs")
    if obs is None and isinstance(saved_cfg, dict):
        sac_cfg = saved_cfg.get("sac", {})
        obs_dim = sac_cfg.get("obs_dim")
        if obs_dim == 512:
            obs = "r3m"
        elif obs_dim is not None:
            obs = "lowdim"
    if obs is None:
        obs = "r3m"
    if obs not in OBSERVATION_BRANCHES:
        raise ValueError(f"Unsupported Obs={obs!r} parsed from {exp_name}")

    obs_mask = kv.get("ObsMask", "Masked")
    if obs == "r3m" and obs_mask not in MASK_BRANCHES:
        raise ValueError(f"Unsupported ObsMask={obs_mask!r} parsed from {exp_name}")

    reward_shaping = None
    reward = kv.get("Reward")
    if reward in REWARD_BRANCH_SETTINGS:
        reward_shaping = REWARD_BRANCH_SETTINGS[reward]["reward_shaping"]

    return {
        "task": task,
        "env_name": env_name,
        "obs": obs,
        "obs_mask": obs_mask,
        "seed": seed,
        "reward_shaping": reward_shaping,
        "reward": reward,
        "horizon": TASK_ENV_KWARGS[task]["horizon"],
        "experiment_name": exp_name,
    }


def print_experiment_settings(exp_dir):
    """Print the rollout settings inferred from exp_dir."""
    config_path = os.path.join(exp_dir, "config.yaml")
    saved_cfg = None
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            saved_cfg = yaml.load(f, Loader=yaml.FullLoader)
    settings = parse_experiment_settings(exp_dir, saved_cfg=saved_cfg)
    tqdm.write(f"Rollout settings for: {exp_dir}", file=_REAL_STDOUT)
    for key in [
        "experiment_name",
        "task",
        "env_name",
        "obs",
        "obs_mask",
        "reward",
        "reward_shaping",
        "seed",
        "horizon",
    ]:
        tqdm.write(f"  {key}: {settings.get(key)}", file=_REAL_STDOUT)
    return settings


def get_checkpoints(ckpt_dir):
    """Scans for .ckpt files and returns them sorted by training step."""
    all_files = glob.glob(os.path.join(ckpt_dir, "*.ckpt"))
    ckpt_list = []
    for filepath in all_files:
        filename = os.path.basename(filepath)
        name_no_ext = os.path.splitext(filename)[0]
        try:
            step = int("".join(filter(str.isdigit, name_no_ext)))
            ckpt_list.append((step, filepath))
        except ValueError:
            continue
    ckpt_list.sort(key=lambda x: x[0])
    return ckpt_list


def load_evaluated_steps(csv_path):
    """Return training steps already present in a success CSV."""
    if not os.path.exists(csv_path):
        return set()
    try:
        df = pd.read_csv(csv_path)
        if "step" not in df.columns:
            return set()
        return set(int(step) for step in df["step"].dropna().tolist())
    except Exception:
        return set()


def get_next_checkpoint(ckpt_dir, evaluated_steps):
    """Rescan checkpoints/ and return the earliest unevaluated (step, path), if any."""
    for step, ckpt_path in get_checkpoints(ckpt_dir):
        if step not in evaluated_steps:
            return step, ckpt_path
    return None, None


def reset_env(env):
    """Gym/Gymnasium compatibility: reset can return obs or (obs, info)."""
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        obs, _info = out
        return obs
    return out


def step_env(env, action):
    """Gym/Gymnasium compatibility: step can return 4-tuple or 5-tuple."""
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        obs, rew, terminated, truncated, info = out
        done = bool(terminated or truncated)
        return obs, rew, done, info
    obs, rew, done, info = out
    return obs, rew, bool(done), info


def load_policy_checkpoint(policy, ckpt_path, device):
    """Robustly load policy weights from common checkpoint formats."""
    checkpoint_data = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint_data, dict):
        if "policy" in checkpoint_data:
            policy.load_state_dict(checkpoint_data["policy"])
            return
        if "state_dict" in checkpoint_data:
            policy.load_state_dict(checkpoint_data["state_dict"])
            return
    policy.load_state_dict(checkpoint_data)


def _get_eef_site_ids(base_env):
    """Resolve MuJoCo site IDs for robot0_eef and robot1_eef. Returns (id0, id1) or (None, None)."""
    if not hasattr(base_env, "sim"):
        return None, None
    model = base_env.sim.model
    # Common robosuite naming patterns (including your env's: robot0_ee / robot1_ee)
    for name0, name1 in [
        ("robot0_ee", "robot1_ee"),
        ("robot0_eef", "robot1_eef"),
        ("Robot0_eef", "Robot1_eef"),
        ("robot0_right_center", "robot1_right_center"),
        ("gripper0_right_grip_site", "gripper1_right_grip_site"),
        ("gripper0_right_ft_frame", "gripper1_right_ft_frame"),
    ]:
        try:
            return model.site_name2id(name0), model.site_name2id(name1)
        except Exception:
            continue
    for i in range(model.nsite):
        name = model.site_id2name(i) if hasattr(model, "site_id2name") else (model.site_names[i] if hasattr(model, "site_names") and i < len(model.site_names) else None)
        if name and any(k in name.lower() for k in ["eef", "ee", "grip", "hand", "tcp", "tool"]):
            for j in range(i + 1, model.nsite):
                n2 = model.site_id2name(j) if hasattr(model, "site_id2name") else (model.site_names[j] if hasattr(model, "site_names") and j < len(model.site_names) else None)
                if n2 and any(k in n2.lower() for k in ["eef", "ee", "grip", "hand", "tcp", "tool"]):
                    return i, j
    return None, None


def _get_ee_pose_from_sim(base_env, site_id_0, site_id_1):
    """
    Get actual EE pose from sim: position (3,) and orientation 3x3 matrix per arm.
    Returns (pos0, pos1, ori0, ori1) or (None, None, None, None) if site IDs invalid.
    """
    if site_id_0 is None or site_id_1 is None:
        return None, None, None, None
    sim = base_env.sim
    pos0 = np.array(sim.data.site_xpos[site_id_0], dtype=np.float64)
    pos1 = np.array(sim.data.site_xpos[site_id_1], dtype=np.float64)
    ori0 = np.array(sim.data.site_xmat[site_id_0], dtype=np.float64).reshape(3, 3)
    ori1 = np.array(sim.data.site_xmat[site_id_1], dtype=np.float64).reshape(3, 3)
    return pos0, pos1, ori0, ori1


def _rotation_matrix_to_axis_angle(R):
    """Convert 3x3 rotation matrix to axis-angle (3,). Returns (ax, ay, az) in radians."""
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    sin_angle = np.sin(angle)
    if np.abs(sin_angle) > 1e-8:
        axis = axis * (angle / sin_angle)
    return axis


def append_csv_row(csv_path, row_dict, header_fields):
    """
    Append one row to CSV immediately.
    """
    file_exists = os.path.exists(csv_path)
    needs_header = True
    if file_exists:
        try:
            needs_header = (os.path.getsize(csv_path) == 0)
        except OSError:
            needs_header = True

    parts = []
    for k in header_fields:
        v = row_dict.get(k, "")
        if isinstance(v, float):
            parts.append(f"{v:.6f}")
        else:
            parts.append(str(v))
    line = ",".join(parts) + "\n"

    with open(csv_path, "a", encoding="utf-8") as f:
        if needs_header:
            f.write(",".join(header_fields) + "\n")
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def evaluate_checkpoints(
    exp_dir,
    num_episodes=50,
    device_name="cuda:0",
    follow=True,
    poll_interval=60,
    skip_existing=False,
):
    # --- 1. Path & Experiment Naming ---
    exp_dir = os.path.normpath(exp_dir)
    seed_folder = os.path.basename(exp_dir)
    exp_parent_folder = os.path.basename(os.path.dirname(exp_dir))
    experiment_name = f"{exp_parent_folder}_{seed_folder}"

    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    if not os.path.exists(ckpt_dir):
        raise ValueError(f"No checkpoints folder found at: {ckpt_dir}")

    # --- 2. Configuration Syncing ---
    exp_config_path = os.path.join(exp_dir, "config.yaml")
    saved_cfg = None
    if os.path.exists(exp_config_path):
        with open(exp_config_path, "r") as f:
            saved_cfg = yaml.load(f, Loader=yaml.FullLoader)

    exp_settings = parse_experiment_settings(exp_dir, saved_cfg=saved_cfg)
    config = env_reward.get_config()

    if os.path.exists(exp_config_path):
        if isinstance(saved_cfg, dict):
            if "action_repeat" in saved_cfg:
                config.action_repeat = saved_cfg["action_repeat"]
            if "frame_stack" in saved_cfg:
                config.frame_stack = saved_cfg["frame_stack"]

            if "sac" in saved_cfg and isinstance(saved_cfg["sac"], dict):
                sac_cfg = saved_cfg["sac"]
                for component in ["actor", "critic"]:
                    if component in sac_cfg and isinstance(sac_cfg[component], dict):
                        if "hidden_dim" in sac_cfg[component]:
                            setattr(getattr(config.sac, component), "hidden_dim", sac_cfg[component]["hidden_dim"])
                        if "hidden_depth" in sac_cfg[component]:
                            setattr(getattr(config.sac, component), "hidden_depth", sac_cfg[component]["hidden_depth"])

    # --- 3. Environment & Policy Initialization ---
    tqdm.write(
        f"\n[Init] Setting up Environment: {exp_settings['env_name']} "
        f"(task={exp_settings['task']}, obs={exp_settings['obs']}, "
        f"obs_mask={exp_settings['obs_mask']}, seed={exp_settings['seed']})",
        file=_REAL_STDOUT,
    )

    env = utils.make_env(
        env_name=exp_settings["env_name"],
        seed=exp_settings["seed"],
        save_dir=None,
        add_episode_monitor=True,
        action_repeat=config.action_repeat,
        frame_stack=config.frame_stack,
        task=exp_settings["task"],
        obs=exp_settings["obs"],
        obs_mask=exp_settings["obs_mask"],
        reward_shaping=exp_settings["reward_shaping"],
    )

    tqdm.write("=" * 40, file=_REAL_STDOUT)
    tqdm.write(f"Observation Dim: {env.observation_space.shape}", file=_REAL_STDOUT)
    tqdm.write(f"Action Dim:      {env.action_space.shape}", file=_REAL_STDOUT)
    tqdm.write(f"Expected horizon: {exp_settings['horizon']} steps/episode", file=_REAL_STDOUT)
    tqdm.write(
        f"Architecture:    {config.sac.actor.hidden_dim} Hidden x {config.sac.actor.hidden_depth} Depth",
        file=_REAL_STDOUT,
    )
    tqdm.write("=" * 40, file=_REAL_STDOUT)

    config.sac.obs_dim = env.observation_space.shape[0]
    config.sac.action_dim = env.action_space.shape[0]
    config.sac.action_range = [
        float(env.action_space.low.min()),
        float(env.action_space.high.max()),
    ]

    device = torch.device(device_name if (device_name != "cpu" and torch.cuda.is_available()) else "cpu")
    policy = agent.SAC(device, config.sac)

    # Physical action bounds used by robosuite (TwoArmHandover, both arms: position delta m, orientation rad, gripper).
    # Same mapping as controller: physical = low + (norm_action + 1) * (high - low) / 2.
    _PHYSICAL_ACTION_LOW = np.array(
        [-0.02, 0, -0.01, 0, 0, 0, -1, -0.02, 0, -0.01, 0, 0, 0, -1], dtype=np.float64
    )
    _PHYSICAL_ACTION_HIGH = np.array(
        [0.02, 0, 0.01, 0, 0, 0, 1, 0.02, 0, 0.01, 0, 0, 0, 1], dtype=np.float64
    )
    # Use physical bounds only if env action dim matches (e.g. 14 for TwoArmHandover)
    action_dim_env = env.action_space.shape[0]
    if action_dim_env == len(_PHYSICAL_ACTION_LOW):
        action_low = _PHYSICAL_ACTION_LOW
        action_high = _PHYSICAL_ACTION_HIGH
    else:
        action_low = action_high = None
        tqdm.write(
            f"[Warning] Env action_dim={action_dim_env} != physical bounds length 14; trajectory CSV will log normalized [-1,1].",
            file=_REAL_STDERR,
        )

    ckpt_list = get_checkpoints(ckpt_dir)
    if not ckpt_list and not follow:
        tqdm.write("No valid checkpoints found.", file=_REAL_STDOUT)
        return

    # --- 4. CSV paths ---
    csv_path = os.path.join(exp_dir, f"{experiment_name}_success.csv")
    csv_fields = ["ckpt_index", "ckpt_total", "step", "success_rate", "num_episodes", "ckpt_path", "timestamp"]

    evaluated_steps = set()
    if skip_existing:
        evaluated_steps = load_evaluated_steps(csv_path)
        if evaluated_steps:
            tqdm.write(
                f"[Init] Skipping {len(evaluated_steps)} checkpoint(s) already in {os.path.basename(csv_path)}",
                file=_REAL_STDOUT,
            )

    if follow:
        tqdm.write(
            f"[Init] Follow mode ON: will rescan for new checkpoints every {poll_interval}s when caught up.",
            file=_REAL_STDOUT,
        )
    else:
        tqdm.write(
            "[Init] Follow mode OFF: will exit once all currently known checkpoints are evaluated.",
            file=_REAL_STDOUT,
        )

    # Trajectory setup: overwrite each run so CSV reflects current (physical) rescaling + joint positions + EE pose + delta EE pose
    traj_csv_path = os.path.join(exp_dir, f"{experiment_name}_real_traj.csv")
    action_dim = config.sac.action_dim
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    has_joint_pos = (
        hasattr(base_env, "sim")
        and hasattr(base_env, "arm0_joint_idxs")
        and hasattr(base_env, "arm1_joint_idxs")
    )
    if has_joint_pos:
        n_joints = len(base_env.arm0_joint_idxs) + len(base_env.arm1_joint_idxs)
        joint_cols = [f"j{i}" for i in range(n_joints)]
    else:
        n_joints = 0
        joint_cols = []

    # EEF pose from sim: site_xpos + site_xmat; delta = current - previous step
    eef_site_id_0, eef_site_id_1 = _get_eef_site_ids(base_env)
    eef_pos_cols = ["eef0_x", "eef0_y", "eef0_z", "eef1_x", "eef1_y", "eef1_z"]
    eef_delta_cols = ["delta_eef0_x", "delta_eef0_y", "delta_eef0_z", "delta_eef1_x", "delta_eef1_y", "delta_eef1_z"]
    eef_ori_delta_cols = ["delta_ori0_ax", "delta_ori0_ay", "delta_ori0_az", "delta_ori1_ax", "delta_ori1_ay", "delta_ori1_az"]
    has_eef_pose = eef_site_id_0 is not None and eef_site_id_1 is not None
    if not has_eef_pose:
        tqdm.write(
            "[Warning] EEF site IDs not found; EE pose and delta columns will be NaN.",
            file=_REAL_STDERR,
        )

    # Always include EE pose + delta columns in the CSV header so you can see them.
    traj_fields = (
        ["step", "episode_idx", "step_idx"]
        + [f"real_a{i}" for i in range(action_dim)]
        + joint_cols
        + eef_pos_cols
        + eef_delta_cols
        + eef_ori_delta_cols
    )
    with open(traj_csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(traj_fields) + "\n")

    # --- 5. Evaluation Loop (rescan before each checkpoint) ---
    results = []
    if skip_existing and os.path.exists(csv_path):
        try:
            results = pd.read_csv(csv_path).to_dict("records")
        except Exception:
            results = []
    start_eval_time = time.time()
    best_so_far = max((row.get("success_rate", -1.0) for row in results), default=-1.0)
    evaluated_count = len(evaluated_steps)

    while True:
        step, ckpt_path = get_next_checkpoint(ckpt_dir, evaluated_steps)
        if step is None:
            if not follow:
                break
            tqdm.write(
                f"[Poll] No new checkpoints; waiting {poll_interval}s before rescanning...",
                file=_REAL_STDERR,
            )
            time.sleep(poll_interval)
            continue

        total_known = len(get_checkpoints(ckpt_dir))
        evaluated_count += 1
        idx = evaluated_count
        tqdm.write(
            f"[CKPT {idx}] Loading step={step}  file={os.path.basename(ckpt_path)}  "
            f"(known={total_known}, done={len(evaluated_steps)})",
            file=_REAL_STDERR,
        )

        try:
            load_policy_checkpoint(policy, ckpt_path, device)
            policy.eval()
        except Exception as e:
            tqdm.write(f"[Error] Skipping step {step} ({os.path.basename(ckpt_path)}): {e}", file=_REAL_STDERR)
            evaluated_steps.add(step)
            continue

        episode_successes = []

        ep_pbar = tqdm(
            range(num_episodes),
            desc=f"Step {step}  [{idx}]",
            unit="ep",
            dynamic_ncols=True,
            leave=True,
            file=_REAL_STDERR,
            ascii=True,
            mininterval=0.1,
        )

        for ep_idx in ep_pbar:
            obs = reset_env(env)
            done = False
            ep_success = 0.0
            step_idx = 0
            # Previous EE pose for delta (per episode); None on first step
            prev_eef_pos0 = prev_eef_pos1 = prev_eef_ori0 = prev_eef_ori1 = None

            while not done:
                with torch.no_grad():
                    norm_action = policy.act(obs, sample=False)

                obs, _, done, info = step_env(env, norm_action)

                # Log actions in physical units (same rescaling as robosuite: low + (a+1)*(high-low)/2)
                if action_low is not None and action_high is not None:
                    na = np.asarray(norm_action, dtype=np.float64).flatten()
                    real_action = action_low + (na + 1.0) * (action_high - action_low) / 2.0
                else:
                    real_action = np.asarray(norm_action).flatten()
                act_vals = real_action.tolist()

                traj_row = {
                    "step": step,
                    "episode_idx": ep_idx,
                    "step_idx": step_idx,
                }
                for i, val in enumerate(act_vals):
                    traj_row[f"real_a{i}"] = val
                # Joint positions (radians) from sim: qpos[robot._ref_joint_pos_indexes] via arm0/arm1_joint_idxs
                if has_joint_pos and n_joints > 0:
                    q0 = base_env.sim.data.qpos[base_env.arm0_joint_idxs]
                    q1 = base_env.sim.data.qpos[base_env.arm1_joint_idxs]
                    for i, val in enumerate(np.concatenate([q0, q1]).tolist()):
                        traj_row[f"j{i}"] = val

                # Actual EE pose from sim (site_xpos, site_xmat) and delta EE pose (current - previous)
                if has_eef_pose:
                    pos0, pos1, ori0, ori1 = _get_ee_pose_from_sim(base_env, eef_site_id_0, eef_site_id_1)

                    for i, val in enumerate(pos0):
                        traj_row[eef_pos_cols[i]] = val
                    for i, val in enumerate(pos1):
                        traj_row[eef_pos_cols[3 + i]] = val

                    # Delta position and delta orientation (axis-angle)
                    if prev_eef_pos0 is not None:
                        delta_pos0 = pos0 - prev_eef_pos0
                        delta_pos1 = pos1 - prev_eef_pos1
                        for i, val in enumerate(delta_pos0):
                            traj_row[eef_delta_cols[i]] = val
                        for i, val in enumerate(delta_pos1):
                            traj_row[eef_delta_cols[3 + i]] = val

                        R_rel0 = ori0 @ prev_eef_ori0.T
                        R_rel1 = ori1 @ prev_eef_ori1.T
                        aa0 = _rotation_matrix_to_axis_angle(R_rel0)
                        aa1 = _rotation_matrix_to_axis_angle(R_rel1)
                        for i, val in enumerate(aa0):
                            traj_row[eef_ori_delta_cols[i]] = val
                        for i, val in enumerate(aa1):
                            traj_row[eef_ori_delta_cols[3 + i]] = val
                    else:
                        for c in eef_delta_cols + eef_ori_delta_cols:
                            traj_row[c] = 0.0

                    prev_eef_pos0, prev_eef_pos1 = pos0.copy(), pos1.copy()
                    prev_eef_ori0, prev_eef_ori1 = ori0.copy(), ori1.copy()
                else:
                    # Keep columns present but mark as missing
                    for c in eef_pos_cols + eef_delta_cols + eef_ori_delta_cols:
                        traj_row[c] = float("nan")

                append_csv_row(traj_csv_path, traj_row, traj_fields)

                if info.get("success", 0.0) > 0.5:
                    ep_success = 1.0
                step_idx += 1

            episode_successes.append(ep_success)
            succ_count = int(np.sum(episode_successes))
            succ_rate = float(np.mean(episode_successes))
            ep_pbar.set_postfix(
                Succ=succ_count,
                Rate=f"{succ_rate:.2f}",
                Best=f"{best_so_far:.2f}",
                Steps=step_idx + 1,
            )

        avg_success = float(np.mean(episode_successes)) if episode_successes else 0.0
        best_so_far = max(best_so_far, avg_success)
        evaluated_steps.add(step)

        existing = {row["step"]: row for row in results if "step" in row}
        existing[step] = {"step": step, "success_rate": avg_success}
        results = sorted(existing.values(), key=lambda row: row["step"])

        row = {
            "ckpt_index": idx,
            "ckpt_total": total_known,
            "step": step,
            "success_rate": avg_success,
            "num_episodes": num_episodes,
            "ckpt_path": ckpt_path,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        append_csv_row(csv_path, row, csv_fields)

        tqdm.write(
            f"[CKPT {idx}] Done step={step}  success={avg_success:.3f}  best={best_so_far:.3f}  "
            f"(known={total_known})",
            file=_REAL_STDERR,
        )

        # Refresh plot as new checkpoints arrive.
        if results:
            df = pd.DataFrame(results).sort_values("step")
            plt.figure(figsize=(10, 6))
            plt.plot(df["step"], df["success_rate"], marker="o", label="Success Rate")
            plt.title(f"Evaluation Success Rate: {experiment_name}")
            plt.xlabel("Training Steps")
            plt.ylabel("Success Rate")
            plt.ylim(-0.05, 1.05)
            plt.grid(True, alpha=0.3)
            plot_path = os.path.join(exp_dir, f"{experiment_name}_success.png")
            plt.savefig(plot_path, bbox_inches="tight")
            plt.close()

    # --- 6. Summary ---
    if results:
        tqdm.write(
            f"\n[Finished] Evaluated {len(evaluated_steps)} checkpoint(s). "
            f"Trajectory saved to: {traj_csv_path}",
            file=_REAL_STDOUT,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Roll out all checkpoints in an RL experiment seed folder. "
            "Task/env/obs settings are inferred automatically from --exp_dir."
        )
    )
    parser.add_argument("--exp_dir", type=str, required=True)
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--print_settings",
        action="store_true",
        help="Print inferred rollout settings for --exp_dir and exit.",
    )
    parser.add_argument(
        "--no_follow",
        action="store_true",
        help="Stop after all currently known checkpoints are evaluated (no polling for new ones).",
    )
    parser.add_argument(
        "--poll_interval",
        type=int,
        default=60,
        help="Seconds to wait before rescanning when caught up (default: 60).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip checkpoint steps already present in the success CSV.",
    )
    args = parser.parse_args()

    if args.print_settings:
        print_experiment_settings(args.exp_dir)
    else:
        evaluate_checkpoints(
            args.exp_dir,
            args.num_episodes,
            device_name=args.device,
            follow=not args.no_follow,
            poll_interval=args.poll_interval,
            skip_existing=args.skip_existing,
        )