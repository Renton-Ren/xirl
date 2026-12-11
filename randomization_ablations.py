import cv2
import numpy as np
import argparse
from pathlib import Path

# --- Config ---
# Change this path if your data is located elsewhere
BASE_PATH = Path("/home/lei/Documents/tong/google-research/xirl/datasets/mydata/handover")

def apply_dr(img, mode):
    """
    Applies Domain Randomization groups based on the ablation mode.
    Mode 'full': All groups
    Mode 'A': No Group 1 (Geometry)
    Mode 'B': No Group 2 (Color)
    Mode 'C': No Group 3 (Noise)
    Mode 'D': No Group 4 (Clarity)
    """
    h, w, c = img.shape
    
    # Define which groups to run based on the ablation key
    do_g1 = mode in ['full', 'B', 'C', 'D']
    do_g2 = mode in ['full', 'A', 'C', 'D']
    do_g3 = mode in ['full', 'A', 'B', 'D']
    do_g4 = mode in ['full', 'A', 'B', 'C']

    # --- Group 1: Geometric & Structural ---
    if do_g1:
        # 1. Rotations & Scaling
        center = (w // 2, h // 2)
        angle = np.random.uniform(-10, 10)
        scale = np.random.uniform(0.9, 1.1)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        # 7. Random Cutouts
        if np.random.rand() < 0.4:
            num_cutouts = np.random.randint(1, 4)
            for _ in range(num_cutouts):
                cw, ch = np.random.randint(20, 60), np.random.randint(20, 60)
                cx, cy = np.random.randint(0, w - cw), np.random.randint(0, h - ch)
                img[cy:cy+ch, cx:cx+cw] = np.random.randint(0, 256, (3,), dtype='uint8')

    # --- Group 2: Photometric & Color ---
    if do_g2:
        # 2. Color Scaling (Contrast/Brightness)
        alpha = np.random.uniform(0.5, 1.5)
        beta = np.random.randint(-40, 40)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        # 3. Channel Shuffling
        if np.random.rand() < 0.3:
            indices = np.random.permutation(3)
            img = img[:, :, indices]
        # 8. HSV Jitter
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] += np.random.uniform(-20, 20)
        hsv[:, :, 1] *= np.random.uniform(0.3, 2.0)
        hsv[:, :, 2] *= np.random.uniform(0.3, 2.0)
        hsv[:, :, 0] = np.clip(hsv[:, :, 0], 0, 179)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # --- Group 3: Sensor Noise ---
    if do_g3:
        # 5. Gaussian Noise
        noise_sigma = np.random.uniform(10, 30)
        noise = np.random.normal(0, noise_sigma, (h, w, c)).astype('int16')
        img = np.clip(img.astype('int16') + noise, 0, 255).astype('uint8')
        # 6. Salt and Pepper
        amount = 0.02
        num_salt = np.ceil(amount * img.size * 0.5)
        coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
        img[tuple(coords)] = 255
        num_pepper = np.ceil(amount * img.size * 0.5)
        coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
        img[tuple(coords)] = 0

    # --- Group 4: Resolution & Clarity ---
    if do_g4:
        # 4. Blur / Sharpen
        if np.random.rand() < 0.3:
            k_size = np.random.choice([3, 5, 7])
            img = cv2.GaussianBlur(img, (k_size, k_size), 0)
        # 9. Pixelation
        if np.random.rand() < 0.2:
            factor = np.random.uniform(0.3, 0.6)
            small = cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    return img

def main():
    parser = argparse.ArgumentParser(description="Run Ablation Study for Domain Randomization")
    parser.add_argument("--mode", type=str, required=True, choices=['full', 'A', 'B', 'C', 'D'],
                        help="Choose Ablation: full (All), A (NoGeo), B (NoColor), C (NoNoise), D (NoClarity)")
    args = parser.parse_args()

    # Mapping for console output clarity
    description = {
        'full': "All DR Groups",
        'A': "Excluding Group 1 (No Geometry)",
        'B': "Excluding Group 2 (No Color)",
        'C': "Excluding Group 3 (No Noise)",
        'D': "Excluding Group 4 (No Clarity)"
    }

    print(f"--- Starting Experiment: {args.mode} ({description[args.mode]}) ---")

    for split in ["train_original", "valid_original"]:
        src_root = BASE_PATH / split
        # Output folder will be named e.g., train_dr_A
        dst_root = BASE_PATH / f"{split}_dr_{args.mode}"
        
        if not src_root.exists():
            print(f"Skipping {split}: Source path not found.")
            continue
            
        dst_root.mkdir(parents=True, exist_ok=True)
        img_files = sorted(list(src_root.rglob("*.png")))
        
        if not img_files:
            print(f"No images found in {src_root}")
            continue

        print(f"Processing {len(img_files)} images for {split}...")

        for img_file in img_files:
            rel_path = img_file.relative_to(src_root)
            dst_file = dst_root / rel_path
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            
            img = cv2.imread(str(img_file))
            if img is None:
                continue
                
            processed_img = apply_dr(img, args.mode)
            cv2.imwrite(str(dst_file), processed_img)
                
    print(f"Finished Experiment {args.mode}. Data saved to folders ending in '_dr_{args.mode}'.")

if __name__ == "__main__":
    main()
