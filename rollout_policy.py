# rollout/rollout_policy.py

import os
import os.path as osp
import argparse

import cv2
import numpy as np
import torch

import utils
from sac import agent
from configs.robosuite.rl import learned_reward
from ml_collections import config_dict

ROLLOUT_ROOT = "/home/lei/Documents/tong/google-research/xirl/rollout/handover_failure/2"
ENV_NAME   = "TwoArmHandover"
SEED       = 0
DEVICE     = "cuda:0"
HORIZON    = 500
TARGET_RES = (112, 112)   # set None for full 640x480
USE_MASK   = True 
CAMERA_NAME = "agentview"  # <--- CHANGE THIS TO ALTER THE VIEW GLOBALLY


# ========================================= #
# Rendering & Masking Logic
# ========================================= #

def get_safe_mask_ids(sim):
    """Finds IDs for Robot and Stick, ignoring Table/Walls."""
    valid_ids = []
    for i, name in enumerate(sim.model.geom_names):
        # Green List: Robot parts and Stick
        is_target = any(k in name for k in ["link", "gripper", "finger", "hand", "shell", "visual", "Cube", "Object", "stick"])
        # Red List: Furniture
        is_garbage = any(k in name for k in ["table", "mount", "pedestal", "floor", "wall", "base"])

        if is_target and not is_garbage:
            valid_ids.append(i)
    return valid_ids


def render_masked_observation(env, mask_ids, target_res=TARGET_RES, camera_name=CAMERA_NAME):
    """
    Universal function to grab a frame, mask it, and resize it.
    Uses manual sim.render() to work even if use_camera_obs=False.
    """
    # Force physics update
    env.unwrapped.sim.forward()
    
    # 1. Manually Render RGB and Segmentation
    img = env.unwrapped.sim.render(camera_name=camera_name, width=640, height=480, depth=False)
    seg = env.unwrapped.sim.render(camera_name=camera_name, width=640, height=480, depth=False, segmentation=True)

    img = np.flipud(img)  # FLIPS IMAGE UPRIGHT
    seg = np.flipud(seg)  # FLIPS MASK UPRIGHT
    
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
    
    if target_res is not None:
        final_img = cv2.resize(masked_img, target_res, interpolation=cv2.INTER_AREA)
    else:
        final_img = masked_img

    return final_img


def render_original_frame(env, target_res=TARGET_RES, camera_name=CAMERA_NAME):
    """
    Render the original RGB frame from the specified camera, flipped upright,
    optionally resized to target_res.
    """
    env.unwrapped.sim.forward()
    img = env.unwrapped.sim.render(
        camera_name=camera_name,
        width=640,
        height=480,
        depth=False,
    )
    img = np.flipud(img)  # flip upright

    if target_res is not None:
        img = cv2.resize(img, target_res, interpolation=cv2.INTER_AREA)

    return img  # RGB


# ========================================= #
# Rollout Logic
# ========================================= #

def rollout_and_save_frames(policy, env, horizon=100, use_mask=True):
    """
    Roll out a policy in env and save each frame as an image in ROLLOUT_ROOT.
    """
    os.makedirs(ROLLOUT_ROOT, exist_ok=True)

    # mask IDs only if needed
    mask_ids = None
    if use_mask:
        mask_ids = get_safe_mask_ids(env.unwrapped.sim)
        print("kept geom ids:", len(mask_ids))

    obs, done = env.reset(), False
    t = 0
    info = {}

    while not done and t < horizon:
        with torch.no_grad():
            action = policy.act(obs, sample=False)

        obs, reward, done, info = env.step(action)

        if use_mask:
            frame = render_masked_observation(env, mask_ids, target_res=TARGET_RES, camera_name=CAMERA_NAME)
        else:
            frame = render_original_frame(env, target_res=TARGET_RES, camera_name=CAMERA_NAME)

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        img_path = osp.join(ROLLOUT_ROOT, f"{t:06d}.png")
        cv2.imwrite(img_path, frame[..., ::-1])  # RGB -> BGR for cv2

        t += 1

    print(f"[rollout] saved {t} frames to: {ROLLOUT_ROOT}")
    if isinstance(info, dict):
        print(f"[rollout] success flag:", info.get("success", 0.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to your SAC checkpoint (.pt / .pth / .ckpt)",
    )
    args = parser.parse_args()
    ckpt_path = args.ckpt_path
    print("[rollout] using ckpt:", ckpt_path)
    print("[rollout] USE_MASK =", USE_MASK)
    print("[rollout] CAMERA_NAME =", CAMERA_NAME)

    config = learned_reward.get_config()

    # Note: still using utils.make_env to instantiate the environment wrapper
    env = utils.make_env(
        env_name=ENV_NAME,
        seed=SEED,
        save_dir=None,
        add_episode_monitor=True,
        action_repeat=config.action_repeat,
        frame_stack=config.frame_stack,
    )

    obs = env.reset()
    config.sac.obs_dim = env.observation_space.shape[0]
    config.sac.action_dim = env.action_space.shape[0]
    config.sac.action_range = [
        float(env.action_space.low.min()),
        float(env.action_space.high.max()),
    ]
    config = config_dict.FrozenConfigDict(config)

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print("[rollout] device:", device)
    policy = agent.SAC(device, config.sac)

    ckpt = torch.load(ckpt_path, map_location=device)
    print("[rollout] ckpt keys:", ckpt.keys())

    if "policy" in ckpt:
        state_dict = ckpt["policy"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    policy.load_state_dict(state_dict)
    policy.eval()
    print("[rollout] checkpoint loaded.")

    rollout_and_save_frames(
        policy=policy,
        env=env,
        horizon=HORIZON,
        use_mask=USE_MASK,
    )


if __name__ == "__main__":
    main()