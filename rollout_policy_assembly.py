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

# Updated constants for the Assembly task
ROLLOUT_ROOT = "/home/lei/Documents/tong/google-research/xirl/rollout/assembly_success"
ENV_NAME   = "TwoArmAssembly"
SEED       = 0
DEVICE     = "cuda:0"
HORIZON    = 500
TARGET_RES = (112, 112)  # set None for full 640x480
USE_MASK = True 


def render_original_frame(env, target_res=TARGET_RES):
    """
    Render the original RGB frame from agentview camera, flipped upright,
    optionally resized to target_res.
    """
    env.unwrapped.sim.forward()
    img = env.unwrapped.sim.render(
        camera_name="agentview",
        width=640,
        height=480,
        depth=False,
    )
    img = np.flipud(img)  # flip upright

    if target_res is not None:
        img = cv2.resize(img, target_res, interpolation=cv2.INTER_AREA)

    return img  # RGB


def rollout_and_save_frames(policy, env, horizon=500, use_mask=False):
    """
    Roll out a policy in env and save each frame as an image in ROLLOUT_ROOT.

    use_mask=False  -> original frames
    use_mask=True   -> masked frames via utils.render_masked_observation
    """
    os.makedirs(ROLLOUT_ROOT, exist_ok=True)

    # mask IDs only if needed - uses the new Green/Red list logic in utils
    mask_ids = None
    if use_mask:
        mask_ids = utils.get_safe_mask_ids(env.unwrapped.sim)
        print("kept geom ids:", len(mask_ids))

    obs, done = env.reset(), False
    t = 0
    info = {}

    while not done and t < horizon:
        with torch.no_grad():
            action = policy.act(obs, sample=False)

        obs, reward, done, info = env.step(action)

        if use_mask:
            # Calls the updated logic in utils
            frame = utils.render_masked_observation(env, mask_ids, target_res=TARGET_RES)
        else:
            frame = render_original_frame(env, target_res=TARGET_RES)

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

    config = env_reward.get_config()

    # Note: utils.make_env now internally handles "TwoArmAssembly"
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