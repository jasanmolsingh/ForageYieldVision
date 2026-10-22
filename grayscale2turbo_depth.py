import os
import glob
import cv2
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
# Input folder containing 16-bit grayscale depth PNGs
INPUT_DIR = r"2026-10-22_093754/depth_full_aligned/png16"

# Output folder for colorized depth maps
OUTPUT_DIR = r"2026-10-21_173208/depth_full_aligned/turbo_color"

# FIXED RANGE SETTINGS (in millimeters, matching OAK-D depth values)
# All pixels <= MIN_DEPTH_MM will take the low end of Turbo (deep blue)
# All pixels >= MAX_DEPTH_MM will take the high end of Turbo (bright red)
MIN_DEPTH_MM = 300.0   # 30 cm minimum
MAX_DEPTH_MM = 3000.0  # 3.0 m maximum

# How to treat invalid / 0 depth values: True = Keep 0 mm as pure Black (0,0,0)
MASK_ZERO_AS_BLACK = True


def convert_depth_to_turbo(input_path: str, output_path: str, d_min: float, d_max: float):
    os.makedirs(output_path, exist_ok=True)
    files = sorted(glob.glob(os.path.join(input_path, "*.png")))

    if not files:
        print(f"❌ No PNG files found in '{input_path}'")
        return

    print(f"Found {len(files)} depth frames. Processing with fixed range: [{d_min} mm, {d_max} mm]...")

    for idx, fpath in enumerate(files):
        fname = os.path.basename(fpath)
        
        # Read raw 16-bit or 8-bit depth image unchanged
        depth_raw = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue

        if len(depth_raw.shape) == 3:
            depth_raw = cv2.cvtColor(depth_raw, cv2.COLOR_BGR2GRAY)

        # Identify valid non-zero depth readings
        valid_mask = depth_raw > 0

        # Clip values strictly between MIN and MAX
        depth_clipped = np.clip(depth_raw.astype(np.float32), d_min, d_max)

        # Normalize strictly to [0, 255] across the fixed scale
        depth_norm = ((depth_clipped - d_min) / (d_max - d_min) * 255.0).astype(np.uint8)

        # Apply OpenCV Turbo Colormap
        turbo_bgr = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)

        # Black out zero/unmeasured pixels
        if MASK_ZERO_AS_BLACK:
            turbo_bgr[~valid_mask] = [0, 0, 0]

        # Save result
        out_file = os.path.join(output_path, fname)
        cv2.imwrite(out_file, turbo_bgr)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(files):
            print(f"  Processed {idx + 1}/{len(files)} frames...")

    print(f"✅ Conversion complete! Images saved to '{output_path}'")


if __name__ == "__main__":
    convert_depth_to_turbo(INPUT_DIR, OUTPUT_DIR, MIN_DEPTH_MM, MAX_DEPTH_MM)