"""
Synchronized video + reward plot visualizer.

Mimics the style of the reference annotation video:
  - Video on the left (~60 % width)
  - Clean white reward plot on the right (~40 % width)
      · grey full-trace behind
      · green filled area + solid line for frames already played
      · large green badge showing the current reward value
      · "Frame X / N" counter at the bottom
  - Thin green progress bar across the very bottom

Controls
--------
  Space   – pause / resume
  Q / Esc – quit
  S       – save current combined frame as PNG

Usage
-----
  conda activate xirl
  python visualize_rollout_reward.py
"""

import os
import glob
import re
import pickle
from io import BytesIO

import cv2
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")          # render off-screen; we blit to OpenCV
import matplotlib.pyplot as plt
from matplotlib import rcParams

from xirl import common

# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE = "/home/lei/Documents/tong/google-research/xirl"

CHECKPOINT_NAME = "4001.ckpt"

# Per-task experiment paths
EXPERIMENT_PATHS = {
    "handover": f"{BASE}/datasets/mydata/handover/pretrain_runs_MaskedDr/dataset=handover_algo=xirl",
    "assembly": f"{BASE}/datasets/mydata/assembly/pretrain_runs_MaskedDr/dataset=assembly_algo=xirl",
}

# Per-task rollout presets  {key: (folder, save_path, title)}
PRESETS = {
    "handover_success": (
        f"{BASE}/rollout/handover_success/0",
        f"{BASE}/handover_success.mp4",
        "handover_success",
    ),
    "handover_failure": (
        f"{BASE}/rollout/handover_failure/2",
        f"{BASE}/handover_failure.mp4",
        "handover_failure",
    ),
    "assembly_success": (
        f"{BASE}/rollout/assembly_success/1",
        f"{BASE}/assembly_success.mp4",
        "assembly_success",
    ),
    "assembly_failure": (
        f"{BASE}/rollout/assembly_failures/2",
        f"{BASE}/assembly_failure.mp4",
        "assembly_failure",
    ),
}

# Defaults (used when running without --run)
EXPERIMENT_PATH = EXPERIMENT_PATHS["handover"]
ROLLOUT_FOLDER  = PRESETS["handover_success"][0]
TASK_NAME       = "handover_success"

# Playback speed: ms to wait between frames (lower = faster)
FRAME_DELAY_MS  = 120

# Height of the green progress bar at the very bottom (pixels)
PROGRESS_BAR_H  = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ==============================================================================


# --------------------------------------------------------------------------- #
#  Helpers                                                                    #
# --------------------------------------------------------------------------- #

def natural_sort_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"([0-9]+)", s)]


def load_config(exp_dir):
    import yaml
    from ml_collections import config_dict
    with open(os.path.join(exp_dir, "config.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    return config_dict.ConfigDict(cfg)


# --------------------------------------------------------------------------- #
#  Reward calculator (same logic as rollout_reward.py)                       #
# --------------------------------------------------------------------------- #

class RewardCalculator:
    def __init__(self, exp_path: str):
        print(f"Loading model from {exp_path} on {DEVICE} …")
        with open(os.path.join(exp_path, "goal_emb.pkl"), "rb") as f:
            self.goal_emb = pickle.load(f)
        with open(os.path.join(exp_path, "distance_scale.pkl"), "rb") as f:
            self.distance_scale = pickle.load(f)

        config = load_config(exp_path)
        self.model = common.get_model(config).to(DEVICE).eval()

        ckpt_path = os.path.join(exp_path, "checkpoints", CHECKPOINT_NAME)
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state = ckpt.get("model") or ckpt.get("state_dict") or ckpt
        self.model.load_state_dict(state)
        print("Model loaded.")

    def reward_for_bgr(self, bgr_img):
        rgb     = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_CUBIC)
        tensor  = (
            torch.from_numpy(resized).permute(2, 0, 1).float()[None, None, ...] / 255.0
        ).to(DEVICE)
        with torch.no_grad():
            out = self.model.infer(tensor)
            emb = out.embs.cpu().numpy() if hasattr(out, "embs") else out.cpu().numpy()
        dist   = np.linalg.norm(emb - self.goal_emb)
        return float(-dist * self.distance_scale)


# --------------------------------------------------------------------------- #
#  Load frames + compute rewards                                              #
# --------------------------------------------------------------------------- #

def load_frames_and_rewards(calc: RewardCalculator, folder: str):
    files = (
        sorted(glob.glob(os.path.join(folder, "*.png")), key=natural_sort_key)
        or sorted(glob.glob(os.path.join(folder, "*.jpg")), key=natural_sort_key)
    )
    if not files:
        raise FileNotFoundError(f"No PNG/JPG images found in {folder}")

    print(f"Found {len(files)} frames. Computing rewards …")
    frames, rewards = [], []
    for i, fp in enumerate(files):
        bgr = cv2.imread(fp)
        if bgr is None:
            continue
        rewards.append(calc.reward_for_bgr(bgr))
        frames.append(bgr)
        if (i + 1) % 10 == 0 or (i + 1) == len(files):
            print(f"  {i+1}/{len(files)}  reward={rewards[-1]:.4f}")
    print("All rewards computed.")
    return frames, rewards


# --------------------------------------------------------------------------- #
#  Pre-render reward panels (matplotlib → BGR numpy arrays)                  #
# --------------------------------------------------------------------------- #

def _fig_to_bgr(fig, w, h):
    """Convert a matplotlib Figure to a BGR numpy array of size (h, w)."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=fig.get_dpi(), bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    arr   = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    panel = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    panel = cv2.resize(panel, (w, h), interpolation=cv2.INTER_AREA)
    return panel


def render_all_panels(rewards, panel_w, panel_h, folder: str = ROLLOUT_FOLDER, title: str = TASK_NAME):
    """Pre-render one plot panel per frame. Returns list of BGR arrays."""
    n = len(rewards)

    # Fixed y-axis: -1 to 0 (raw reward range, no normalization)
    task_y_range = {
        "handover": (-0.90, -0.55),
        "assembly": (-0.75, -0.40),
    }
    # Infer task from folder path
    task_key = "assembly" if "assembly" in folder.lower() else "handover"
    r_min, r_max = task_y_range[task_key]

    # View name derived from folder path
    parts     = folder.rstrip("/").split("/")
    view_name = f"{parts[-2]}/{parts[-1]}"

    # Colour palette (matching reference)
    GREEN_FILL  = "#2ecc71"
    GREEN_LINE  = "#27ae60"
    GREEN_BADGE = "#27ae60"
    GREY_TRACE  = "#cccccc"
    BG          = "white"

    # Font sizes scale with panel size
    dpi      = 300
    fig_w_in = panel_w / dpi
    fig_h_in = panel_h / dpi

    rcParams.update({"font.family": "DejaVu Sans"})

    panels = []
    x      = np.arange(n)

    print(f"Pre-rendering {n} plot panels …")
    for i in range(n):
        fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in), dpi=dpi)
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)

        # Full grey background trace
        ax.plot(x, rewards, color=GREY_TRACE, linewidth=1.2, zorder=1)

        # Green line for frames already played (no fill/shade)
        ax.plot(x[: i + 1], rewards[: i + 1],
                color=GREEN_LINE, linewidth=2.2, zorder=3)

        # Current dot
        ax.plot(x[i], rewards[i], "o",
                color=GREEN_LINE, markersize=8, zorder=4,
                markerfacecolor=GREEN_LINE, markeredgecolor="white",
                markeredgewidth=1.5)

        # Axes limits & ticks
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(r_min, r_max)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
        ax.tick_params(axis="y", labelsize=7, colors="#555555")
        ax.set_xticks([])
        ax.tick_params(left=True, right=False, top=False, bottom=False,
                       length=3, color="#aaaaaa")

        # Grid (horizontal only)
        ax.yaxis.grid(True, color="#e0e0e0", linewidth=0.8)
        ax.set_axisbelow(True)

        # Spines
        for spine in ("top", "right", "bottom"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#cccccc")

        # Labels
        ax.set_ylabel("Reward", fontsize=9, color="#555555", labelpad=4)
        ax.set_xlabel(f"Frame {i + 1} / {n}",
                      fontsize=8, color="#555555", labelpad=4)
        ax.set_title(title,
                     fontsize=9, color="#333333", pad=6)

        # Current-value badge (top-right corner)
        ax.text(0.97, 0.97, f"{rewards[i]:.4f}",
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=15, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.35",
                          facecolor=GREEN_BADGE, edgecolor="none"))

        plt.tight_layout(pad=0.6)
        panels.append(_fig_to_bgr(fig, panel_w, panel_h))

        if (i + 1) % 10 == 0 or (i + 1) == n:
            print(f"  rendered {i+1}/{n}")

    print("All panels ready.")
    return panels


# --------------------------------------------------------------------------- #
#  Main display loop (OpenCV)                                                 #
# --------------------------------------------------------------------------- #

def run(frames, rewards, save_path: str, folder: str = ROLLOUT_FOLDER, title: str = TASK_NAME):
    n = len(frames)

    # Resize all video frames to a common height
    target_h = 1080    # video height in pixels
    vid_panels = []
    for bgr in frames:
        h, w = bgr.shape[:2]
        new_w = int(w * target_h / h)
        vid_panels.append(cv2.resize(bgr, (new_w, target_h)))

    vid_w  = vid_panels[0].shape[1]
    # Plot panel: 4:3 aspect ratio (width = 4/3 × height), keeping height fixed
    plot_w = int(target_h * 4 / 3)

    # Pre-render reward plot panels
    plot_panels = render_all_panels(rewards, plot_w, target_h, folder, title)

    paused  = False
    idx     = 0
    total_w = vid_w + plot_w
    total_h = target_h + PROGRESS_BAR_H

    # --- Video writer ---
    fps    = max(1, int(1000 / FRAME_DELAY_MS))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(save_path, fourcc, fps, (total_w, total_h))
    print(f"Saving video to: {save_path}  ({fps} fps, {total_w}×{total_h})")

    print("\nWindow open.  Space = pause/resume  |  Q/Esc = quit  |  S = save frame")

    while True:
        vid_bgr  = vid_panels[idx]
        plot_bgr = plot_panels[idx]

        row = np.hstack([vid_bgr, plot_bgr])

        # Progress bar
        bar = np.full((PROGRESS_BAR_H, total_w, 3), 220, dtype=np.uint8)
        filled = max(1, int((idx + 1) / n * total_w))
        bar[:, :filled] = [80, 200, 120]   # BGR green

        display = np.vstack([row, bar])

        # Write every frame once (first full pass through, no duplicates)
        if idx < n and writer.isOpened():
            writer.write(display)

        cv2.imshow("Rollout + Reward  (Space=pause  Q=quit)", display)

        key = cv2.waitKey(FRAME_DELAY_MS) & 0xFF
        if key in (ord("q"), ord("Q"), 27):    # Q or Esc
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("s"), ord("S")):
            snap_path = f"frame_{idx:03d}_combined.png"
            cv2.imwrite(snap_path, display)
            print(f"Saved snapshot → {snap_path}")

        if not paused:
            idx = (idx + 1) % n

    writer.release()
    print(f"Video saved → {save_path}")
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
#  Entry point                                                                #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rollout reward visualizer")
    parser.add_argument(
        "--task",
        choices=["handover", "assembly"],
        default="handover",
        help="Which task's pretrained model to use (default: handover)",
    )
    parser.add_argument(
        "--run",
        choices=["success", "failure", "both"],
        default="both",
        help="Which rollout preset to visualize (default: both)",
    )
    parser.add_argument(
        "--folder",
        default=None,
        help="Custom rollout folder — overrides --task and --run",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Custom output .mp4 path (used together with --folder)",
    )
    args = parser.parse_args()

    # Resolve which model to load
    exp_path = EXPERIMENT_PATHS[args.task]

    # Resolve which rollouts to process
    if args.folder:
        save_path = args.save or os.path.join(
            BASE, os.path.basename(args.folder.rstrip("/")) + ".mp4"
        )
        title = os.path.basename(args.folder.rstrip("/"))
        runs = [(args.folder, save_path, title)]
    elif args.run == "both":
        runs = [PRESETS[f"{args.task}_success"], PRESETS[f"{args.task}_failure"]]
    else:
        runs = [PRESETS[f"{args.task}_{args.run}"]]

    calc = RewardCalculator(exp_path)

    for folder, save_path, title in runs:
        print(f"\n{'='*60}")
        print(f"Task : {args.task}  |  Run: {title}")
        print(f"Folder : {folder}")
        print(f"{'='*60}")
        frames, rewards = load_frames_and_rewards(calc, folder)
        run(frames, rewards, save_path, folder, title)
