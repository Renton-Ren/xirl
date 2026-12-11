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

# --- Constants from your Assembly Task ---
ROLLOUT_ROOT = "/home/lei/Documents/tong/google-research/xirl/rollout/success_dr"
ENV_NAME   = "TwoArmAssembly"
SEED       = 0
DEVICE     = "cuda:0"
HORIZON    = 500
TARGET_RES = (224, 224) 

def apply_dr_logic(env, mask_ids):
    """
    Your specific DR logic: Camera jitter, Segmentation Masking, 
    and Visual Augmentation.
    """
    model = env.unwrapped.sim.model
    
    # 1. Camera Dynamics Jitter
    try:
        cam_id = model.camera_name2id("agentview")
        model.cam_pos[cam_id] += np.random.uniform(-0.001, 0.001, size=3)
        model.cam_quat[cam_id] += np.random.uniform(-0.001, 0.001, size=4)
        model.cam_quat[cam_id] /= np.linalg.norm(model.cam_quat[cam_id])
    except Exception:
        pass

    env.unwrapped.sim.forward()

    # 2. Render RGB and Segmentation
    img = env.unwrapped.sim.render(camera_name="agentview", width=640, height=480, depth=False)
    seg = env.unwrapped.sim.render(camera_name="agentview", width=640, height=480, depth=False, segmentation=True)
    img = np.flipud(img)
    seg = np.flipud(seg)
    if seg.ndim == 3: 
        seg = seg[..., 1]
    
    mask = np.isin(seg, mask_ids)

    # 3. Visual DR (Erosion/Dilation + Brightness/Contrast)
    kernel = np.ones((3,3), np.uint8)
    if np.random.rand() > 0.5:
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=np.random.randint(1, 3))
    else:
        mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=np.random.randint(1, 3))

    alpha = np.random.uniform(0.8, 1.2) 
    beta = np.random.randint(-1.1, 1.1)  
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    mask_3d = np.repeat(mask[..., None], 3, axis=-1)
    noise = np.random.randint(0, 15, img.shape, dtype='uint8')
    masked_img = np.where(mask_3d > 0, img, noise)

    # 4. Random Crop & Resize
    h, w = masked_img.shape[:2]
    pad = 8
    top, left = np.random.randint(0, pad), np.random.randint(0, pad)
    cropped = masked_img[top:h-pad+top, left:w-pad+left]
    
    return cv2.resize(cropped, TARGET_RES, interpolation=cv2.INTER_AREA)

def rollout_and_save_frames(policy, env, horizon=500):
    """
    Uses the rollout structure of the reference code while 
    calling the custom DR logic for frame generation.
    """
    os.makedirs(ROLLOUT_ROOT, exist_ok=True)

    # Get mask IDs using the logic from your raw script
    mask_ids = []
    sim = env.unwrapped.sim
    for i, name in enumerate(sim.model.geom_names):
        is_target = any(k in name for k in ["link", "gripper", "finger", "hand", "shell", "visual", "stick"])
        is_garbage = any(k in name for k in ["table", "mount", "pedestal", "floor", "wall", "base"])
        if is_target and not is_garbage:
            mask_ids.append(i)
    
    print(f"Tracking {len(mask_ids)} geoms for masking.")

    obs, done = env.reset(), False
    t = 0
    
    while not done and t < horizon:
        with torch.no_grad():
            action = policy.act(obs, sample=False)

        obs, reward, done, info = env.step(action)

        # Apply your DR logic to get the frame
        frame = apply_dr_logic(env, mask_ids)

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        # Save frame
        img_path = osp.join(ROLLOUT_ROOT, f"{t:06d}.png")
        cv2.imwrite(img_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        t += 1

    print(f"[rollout] saved {t} DR frames to: {ROLLOUT_ROOT}")
    if isinstance(info, dict):
        print(f"[rollout] success flag:", info.get("success", 0.0))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    args = parser.parse_args()

    config = env_reward.get_config()
    env = utils.make_env(
        env_name=ENV_NAME,
        seed=SEED,
        save_dir=None,
        add_episode_monitor=True,
        action_repeat=config.action_repeat,
        frame_stack=config.frame_stack,
    )

    # Policy Setup
    config.sac.obs_dim = env.observation_space.shape[0]
    config.sac.action_dim = env.action_space.shape[0]
    config.sac.action_range = [
        float(env.action_space.low.min()),
        float(env.action_space.high.max()),
    ]
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    policy = agent.SAC(device, config.sac)

    # Load Weights
    ckpt = torch.load(args.ckpt_path, map_location=device)
    state_dict = ckpt.get("policy", ckpt.get("state_dict", ckpt))
    policy.load_state_dict(state_dict)
    policy.eval()

    rollout_and_save_frames(policy=policy, env=env, horizon=HORIZON)

if __name__ == "__main__":
    main()