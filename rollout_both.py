import os
import os.path as osp
import argparse

import cv2
import numpy as np
import torch

import utils
from sac import agent
from configs.robosuite.rl import env_reward
from ml_collections import config_dict

# --- Configuration ---
ROLLOUT_BASE = "/home/lei/Documents/tong/google-research/xirl/rollout"
ENV_NAME     = "TwoArmHandover"
SEED         = 0
DEVICE       = "cuda:0"
HORIZON      = 500
# Resolution: (Width, Height)
TARGET_RES   = (1280, 960) 


def render_original_frame(env, width=1280, height=960):
    """
    Render the original RGB frame from agentview camera at high resolution.
    """
    env.unwrapped.sim.forward()
    # Render directly at the target resolution
    img = env.unwrapped.sim.render(
        camera_name="agentview",
        width=width,
        height=height,
        depth=False,
    )
    img = np.flipud(img)  # flip upright to correct MuJoCo rendering
    return img  # RGB


def rollout_and_save_both(policy, env, horizon=500):
    """
    Roll out a policy and save BOTH masked and raw frames to separate folders.
    Guarantees 'horizon' steps are recorded, even if success occurs earlier.
    """
    # 1. Setup Directories
    masked_dir = osp.join(ROLLOUT_BASE, "success_masked")
    raw_dir = osp.join(ROLLOUT_BASE, "success_raw")

    os.makedirs(masked_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    
    print(f"[rollout] Output directories established:")
    print(f"          Masked: {masked_dir}")
    print(f"          Raw:    {raw_dir}")

    # 2. Get Mask IDs
    mask_ids = utils.get_safe_mask_ids(env.unwrapped.sim)
    print("kept geom ids:", len(mask_ids))

    obs = env.reset()
    t = 0
    info = {}
    success_encountered = False

    # UPDATED: Loop runs strictly until 'horizon' is reached
    while t < horizon:
        with torch.no_grad():
            action = policy.act(obs, sample=False)

        obs, reward, done, info = env.step(action)

        # Track if success happened at any point
        if info.get("success", 0.0) > 0.0:
            success_encountered = True

        # --- A. Render Masked Frame ---
        # utils.render_masked_observation must accept target_res as (W, H)
        masked_frame = utils.render_masked_observation(
            env, 
            mask_ids, 
            target_res=TARGET_RES
        )

        # --- B. Render Raw Frame ---
        # Pass dimensions explicitly to match TARGET_RES
        raw_frame = render_original_frame(
            env, 
            width=TARGET_RES[0], 
            height=TARGET_RES[1]
        )

        # --- C. Save Frames ---
        # Ensure uint8 and correct color space (RGB -> BGR for OpenCV)
        if masked_frame.dtype != np.uint8:
            masked_frame = np.clip(masked_frame, 0, 255).astype(np.uint8)
        
        if raw_frame.dtype != np.uint8:
            raw_frame = np.clip(raw_frame, 0, 255).astype(np.uint8)

        img_name = f"{t:06d}.png"
        
        cv2.imwrite(osp.join(masked_dir, img_name), masked_frame[..., ::-1])
        cv2.imwrite(osp.join(raw_dir, img_name), raw_frame[..., ::-1])

        t += 1

    print(f"[rollout] Saved {t} frames pair to {ROLLOUT_BASE}")
    print(f"[rollout] Episode Success: {success_encountered}")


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
    print(f"[rollout] Resolution set to: {TARGET_RES}")

    config = env_reward.get_config()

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

    # Load Checkpoint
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

    rollout_and_save_both(
        policy=policy,
        env=env,
        horizon=HORIZON
    )


if __name__ == "__main__":
    main()