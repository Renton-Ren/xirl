import os
import glob
import cv2
import torch
import numpy as np
import pickle
import matplotlib.pyplot as plt
import re
import csv
from xirl import common

# ==============================================================================
# CONFIGURATION
# ==============================================================================
EXPERIMENT_PATH = "/home/lei/Documents/tong/google-research/xirl/datasets/mydata/handover/pretrain_runs_modeD/dataset=handover_algo=xirl"
CHECKPOINT_NAME = "4001.ckpt"

DATASET_ROOT = "/home/lei/Documents/tong/google-research/xirl/datasets/mydata/handover"

ROLLOUT_FOLDERS = {
    "Success Run": "/home/lei/Documents/tong/google-research/xirl/rollout/handover_success/0",
    "Failure Run": "/home/lei/Documents/tong/google-research/xirl/rollout/handover_failure/1"
}

# --- HUMAN DEMO SWITCH ---
# Set to False to completely skip human demo processing, plotting, and CSV logging
USE_HUMAN_DEMO = False 

HUMAN_DEMO_PATH = "/home/lei/Documents/tong/google-research/xirl/datasets/mydata/assembly/train/with_notches/01"

CSV_OUTPUT_DIR = "/home/lei/Documents/tong/google-research/xirl/rollout/reward_comparison"

# FIX: Corrected the torch attribute error
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================================================================
# HELPER FUNCTIONS & CALCULATOR CLASS
# ==============================================================================

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

def load_config_from_dir(exp_dir):
    import yaml
    from ml_collections import config_dict
    with open(os.path.join(exp_dir, "config.yaml"), "r") as fp:
        cfg = yaml.load(fp, Loader=yaml.FullLoader)
    return config_dict.ConfigDict(cfg)

class DistanceCalculator:
    def __init__(self, experiment_path, checkpoint_name):
        self.device = DEVICE
        print(f"Initializing DistanceCalculator on {self.device}...")

        goal_path = os.path.join(experiment_path, "goal_emb.pkl")
        with open(goal_path, "rb") as f:
            self.goal_emb = pickle.load(f)
        
        scale_path = os.path.join(experiment_path, "distance_scale.pkl")
        with open(scale_path, "rb") as f:
            self.distance_scale = pickle.load(f)

        config = load_config_from_dir(experiment_path)
        self.model = common.get_model(config).to(self.device).eval()
        
        ckpt_path = os.path.join(experiment_path, "checkpoints", checkpoint_name)
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        
        if "model" in checkpoint:
            self.model.load_state_dict(checkpoint["model"])
        elif "state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

    def process_folder(self, folder_path):
        image_files = sorted(glob.glob(os.path.join(folder_path, "*.png")), key=natural_sort_key)
        if not image_files:
            image_files = sorted(glob.glob(os.path.join(folder_path, "*.jpg")), key=natural_sort_key)
        
        if not image_files:
            return []

        rewards = []
        for img_path in image_files:
            rew = self._get_single_reward(img_path)
            if rew is not None:
                rewards.append(rew)
        return rewards

    def _get_single_reward(self, image_path):
        img = cv2.imread(image_path)
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float()
        img_tensor = img_tensor[None, None, ...] / 255.0
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            output = self.model.infer(img_tensor)
            current_emb = output.embs.cpu().numpy() if hasattr(output, 'embs') else output.cpu().numpy()

        dist = np.linalg.norm(current_emb - self.goal_emb)
        reward = -1.0 * dist * self.distance_scale
        return reward

# ==============================================================================
# MAIN PLOTTING LOOP
# ==============================================================================

def main():
    calc = DistanceCalculator(EXPERIMENT_PATH, CHECKPOINT_NAME)
    plt.figure(figsize=(12, 8))
    
    # 1. Training videos
    if os.path.exists(DATASET_ROOT):
        video_folders = [f.path for f in os.scandir(DATASET_ROOT) if f.is_dir()]
        video_folders.sort(key=lambda x: natural_sort_key(os.path.basename(x)))
        print(f"Found {len(video_folders)} training videos.")
        count = 0
        for video_path in video_folders:
            rewards = calc.process_folder(video_path)
            if rewards:
                lbl = "Experiment Videos" if count == 0 else "_nolegend_"
                plt.plot(rewards, color='green', linewidth=1, alpha=0.3, label=lbl)
                count += 1

    # 2. Success and Failure Comparison
    print("\nProcessing Comparison Rolls...")
    success_rewards = []
    failure_rewards = []
    human_rewards = []

    if os.path.exists(ROLLOUT_FOLDERS["Success Run"]):
        success_rewards = calc.process_folder(ROLLOUT_FOLDERS["Success Run"])
        if success_rewards:
            plt.plot(success_rewards, color='red', linewidth=2.0, label="Success Run")

    if os.path.exists(ROLLOUT_FOLDERS["Failure Run"]):
        failure_rewards = calc.process_folder(ROLLOUT_FOLDERS["Failure Run"])
        if failure_rewards:
            plt.plot(failure_rewards, color='blue', linewidth=2.0, label="Failure Run")

    # 3. Human Demo Processing
    if USE_HUMAN_DEMO:
        print("\nProcessing Human Demo...")
        if os.path.exists(HUMAN_DEMO_PATH):
            human_rewards = calc.process_folder(HUMAN_DEMO_PATH)
            if human_rewards:
                plt.plot(human_rewards, color='orange', linewidth=2.5, linestyle='--', label="Human Demo")
        else:
            print(f"Warning: Human demo path not found -> {HUMAN_DEMO_PATH}")
    else:
        print("\nSkipping Human Demo processing (USE_HUMAN_DEMO is False).")

    # Plot Settings
    plt.title("Reward Curve Comparison")
    plt.xlabel("Frame")
    plt.ylabel("Reward")
    plt.legend(loc='lower right') # Moved legend so it doesn't cover top curves
    plt.grid(True, alpha=0.3)
    plt.ylim(-1, 0)
    plt.savefig("comparison_reward_plot.png")
    print("\nPlot saved to comparison_reward_plot.png")

    # 4. CSV Output
    if success_rewards and failure_rewards:
        os.makedirs(CSV_OUTPUT_DIR, exist_ok=True)
        csv_path = os.path.join(CSV_OUTPUT_DIR, "reward_comparison.csv")
        
        # Determine the shortest sequence among the available arrays
        lengths = [len(success_rewards), len(failure_rewards)]
        
        # Only include human_rewards in lengths calculation if it has data
        if human_rewards:
            lengths.append(len(human_rewards))
            
        min_len = min(lengths)
        
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            
            if human_rewards:
                writer.writerow(["Frame", "Success_Reward", "Failure_Reward", "Human_Reward", "Subtraction (S-F)"])
                for i in range(min_len):
                    writer.writerow([
                        i, 
                        success_rewards[i], 
                        failure_rewards[i], 
                        human_rewards[i], 
                        success_rewards[i] - failure_rewards[i]
                    ])
            else:
                writer.writerow(["Frame", "Success_Reward", "Failure_Reward", "Subtraction (S-F)"])
                for i in range(min_len):
                    writer.writerow([
                        i, 
                        success_rewards[i], 
                        failure_rewards[i], 
                        success_rewards[i] - failure_rewards[i]
                    ])
        
        print(f"Comparison CSV saved to: {csv_path}")

if __name__ == "__main__":
    main()
