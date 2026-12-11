import glob
import os
import pickle
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from xirl import common

# ==============================================================================
# CONFIGURATION
# ==============================================================================
EXPERIMENT_PATH = "/home/lei/Documents/tong/google-research/xirl/datasets/mydata/handover/pretrain_runs_modeD/dataset=handover_algo=xirl"
CHECKPOINT_NAME = "4001.ckpt"

ROLLOUT_ROOTS = {
    "Failure": "/home/lei/Documents/tong/google-research/xirl/rollout/handover_failure",
    "Success": "/home/lei/Documents/tong/google-research/xirl/rollout/handover_success",
}

TOTAL_LINES = 10
LINES_PER_ROOT = TOTAL_LINES // len(ROLLOUT_ROOTS)
OUTPUT_PLOT = "comparison_reward_10_plot.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==============================================================================
# HELPER FUNCTIONS & CALCULATOR CLASS
# ==============================================================================
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split("([0-9]+)", s)]


def load_config_from_dir(exp_dir):
    import yaml
    from ml_collections import config_dict

    with open(os.path.join(exp_dir, "config.yaml"), "r") as fp:
        cfg = yaml.load(fp, Loader=yaml.FullLoader)
    return config_dict.ConfigDict(cfg)


def find_rollout_folders(root_dir):
    if not os.path.exists(root_dir):
        print(f"Warning: rollout root not found -> {root_dir}")
        return []

    folders = []
    for entry in os.scandir(root_dir):
        if not entry.is_dir():
            continue

        image_files = glob.glob(os.path.join(entry.path, "*.png"))
        image_files += glob.glob(os.path.join(entry.path, "*.jpg"))
        if image_files:
            folders.append(entry.path)

    return sorted(folders, key=lambda x: natural_sort_key(os.path.basename(x)))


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

        rewards = []
        for img_path in image_files:
            rew = self._get_single_reward(img_path)
            if rew is not None:
                rewards.append(rew)
        return rewards

    def _get_single_reward(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float()
        img_tensor = img_tensor[None, None, ...] / 255.0
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            output = self.model.infer(img_tensor)
            current_emb = output.embs.cpu().numpy() if hasattr(output, "embs") else output.cpu().numpy()

        dist = np.linalg.norm(current_emb - self.goal_emb)
        reward = -1.0 * dist * self.distance_scale
        return reward


# ==============================================================================
# MAIN PLOTTING LOOP
# ==============================================================================
def main():
    calc = DistanceCalculator(EXPERIMENT_PATH, CHECKPOINT_NAME)

    folders_by_label = {
        label: find_rollout_folders(root_dir)
        for label, root_dir in ROLLOUT_ROOTS.items()
    }

    selected = []
    for label, folders in folders_by_label.items():
        selected.extend((label, folder) for folder in folders[:LINES_PER_ROOT])

    remaining_slots = TOTAL_LINES - len(selected)
    if remaining_slots > 0:
        already_selected = {folder for _, folder in selected}
        extras = []
        for label, folders in folders_by_label.items():
            extras.extend((label, folder) for folder in folders if folder not in already_selected)
        selected.extend(extras[:remaining_slots])

    selected = selected[:TOTAL_LINES]
    if not selected:
        print("No rollout folders with images were found.")
        return

    print(f"Plotting {len(selected)} rollout reward curves:")
    plt.figure(figsize=(12, 8))

    colors = {
        "Failure": "blue",
        "Success": "red",
    }
    label_counts = {label: 0 for label in ROLLOUT_ROOTS}

    for label, folder in selected:
        rewards = calc.process_folder(folder)
        if not rewards:
            print(f"Skipping empty rollout folder: {folder}")
            continue

        rollout_name = os.path.basename(folder)
        print(f"  {label} {rollout_name}: {len(rewards)} frames")

        label_counts[label] += 1
        plot_label = label if label_counts[label] == 1 else "_nolegend_"
        rewards = rewards[:500]
        x_values = range(len(rewards))
        plt.plot(
            x_values,
            rewards,
            color=colors.get(label),
            linewidth=1.8,
            alpha=0.75,
            label=plot_label,
        )

    plt.title("Reward Curve Comparison: 10 Rollouts")
    plt.xlabel("Frame")
    plt.ylabel("Reward")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 499)
    plt.ylim(-1, 0)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT)
    print(f"\nPlot saved to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
