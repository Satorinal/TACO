#!/usr/bin/env python3
"""
Downsample-first Gaussian heatmap generation for hand keypoints with out-of-bounds masking.

Behavior:
 - If a keypoint coordinate is NaN -> treat as invalid: channel left all-zero, valid_mask=0.
 - If either x or y is outside HR image bounds [0, W_HR-1] or [0, H_HR-1] -> treat as invalid: channel all-zero, valid_mask=0.
 - Only when both x and y are finite and within bounds do we:
     - clamp (redundant), map HR -> LR by dividing by S, draw LR gaussian with sigma=sigma_low,
     - normalize channel peak to 1 and set valid_mask=1.
 - Save 'tensor' and 'meta' with 'valid_mask' in out file.

Usage:
  python make_hand_heatmaps_downsample_first_mask_out_of_bounds.py --root_dir ... --triplet ... --sequence_name ... --out_dir ... --sigma_low 1.2
"""

import os
import argparse
import pickle
import numpy as np
import torch
from tqdm import tqdm

# camera list
cams = ["22139946","22139916","22139913","22139911",
        "22139910","22139909","22139905","22070938"]

# constants
W_HR = 832
H_HR = 480
S = 8
W_LR = W_HR // S  # 104
H_LR = H_HR // S  # 60

FRAME_COUNT = 81
KEEP_FRAME_IDX = [0] + [i for i in range(4, FRAME_COUNT, 4)]
assert len(KEEP_FRAME_IDX) == 21

def make_full_lr_gaussian(center_x, center_y, lr_w, lr_h, sigma_lr):
    """Return full LR gaussian map (lr_h, lr_w) float32."""
    xs = np.arange(0, lr_w, dtype=np.float32)
    ys = np.arange(0, lr_h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    sigma = float(sigma_lr)
    if sigma <= 0:
        sigma = 1e-6
    gauss = np.exp(-((xv - center_x) ** 2 + (yv - center_y) ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    return gauss

def process_pkl_downsample_first_mask_oob(pkl_path, sigma_low=1.0):
    """
    Downsample-first processing with out-of-bounds masking:
      - NaN coords -> invalid (all-zero)
      - If either coord is out of HR bounds [0, W_HR-1] / [0, H_HR-1] -> invalid (all-zero)
      - Otherwise clamp coords to [0, W_HR-1]/[0, H_HR-1], map to LR and draw gaussian
    Returns tensor and meta (contains valid_mask).
    """
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    if 'right_hand_2d' not in data or 'left_hand_2d' not in data:
        raise KeyError(f"{pkl_path} missing keys 'right_hand_2d'/'left_hand_2d'")

    right = np.asarray(data['right_hand_2d'], dtype=np.float32)  # (81,21,2)
    left  = np.asarray(data['left_hand_2d'], dtype=np.float32)

    if right.shape[0] != FRAME_COUNT or left.shape[0] != FRAME_COUNT:
        raise ValueError(f"Unexpected frame count in {pkl_path}: right {right.shape}, left {left.shape}")
    if right.shape[1] != 21 or left.shape[1] != 21:
        raise ValueError(f"Unexpected keypoint count in {pkl_path}: right {right.shape}, left {left.shape}")

    frames_out = len(KEEP_FRAME_IDX)
    channels = 42
    out = np.zeros((frames_out, channels, H_LR, W_LR), dtype=np.float32)
    valid_mask = np.zeros((frames_out, channels), dtype=np.uint8)  # 1 if valid (in-bounds and not NaN)

    sigma_lr = float(sigma_low)  # sigma_low interpreted in LR pixels

    for fi, frame_idx in enumerate(KEEP_FRAME_IDX):
        ch = 0
        for hand in (right, left):
            kp_frame = hand[frame_idx]  # (21,2)
            for k in range(21):
                cx_hr, cy_hr = kp_frame[k]  # HR coords

                # NaN check -> invalid
                if np.isnan(cx_hr) or np.isnan(cy_hr):
                    ch += 1
                    continue

                # Check bounds: if either x or y out of [0, W_HR-1]/[0, H_HR-1], treat invalid
                if (cx_hr < 0.0) or (cx_hr > float(W_HR - 1)) or (cy_hr < 0.0) or (cy_hr > float(H_HR - 1)):
                    # leave zeros and valid_mask stays 0
                    ch += 1
                    continue

                # Otherwise it's valid
                valid_mask[fi, ch] = 1

                # Clamp (redundant since we checked bounds) then map to LR
                cx_hr_clamped = float(np.clip(cx_hr, 0.0, float(W_HR - 1)))
                cy_hr_clamped = float(np.clip(cy_hr, 0.0, float(H_HR - 1)))
                cx_lr = cx_hr_clamped / S
                cy_lr = cy_hr_clamped / S

                # Create LR gaussian
                lr_map = make_full_lr_gaussian(cx_lr, cy_lr, W_LR, H_LR, sigma_lr)

                # Normalize peak to 1 if non-zero
                maxval = lr_map.max()
                if maxval > 0:
                    lr_map = lr_map / maxval

                out[fi, ch] = lr_map
                ch += 1

    out = np.clip(out, 0.0, 1.0)
    tensor = torch.from_numpy(out)
    meta = {
        'orig_size': (W_HR, H_HR),
        'lr_size': (W_LR, H_LR),
        'keep_frames': KEEP_FRAME_IDX,
        'sigma_low': sigma_low,
        'mode': 'downsample_first_mask_oob',
        'valid_mask': valid_mask  # uint8 0/1: 1 if in-bounds & not NaN
    }
    return tensor, meta

def find_pkl_files(folder):
    files = []
    for cam in cams:
        fname = f"{cam}_2d_joints.pkl"
        p = os.path.join(folder, fname)
        if os.path.isfile(p):
            files.append((cam, p))
        else:
            print(f"Warning: expected file not found: {p}")
    return files

def main(root_dir, triplet, sequence_name, out_dir, sigma_low=1.2, blur_factor=0.6):
    target_folder = os.path.join(root_dir, triplet, sequence_name)
    if not os.path.isdir(target_folder):
        raise FileNotFoundError(f"Target folder not found: {target_folder}")

    out_subdir = os.path.join(out_dir, triplet, sequence_name)
    os.makedirs(out_subdir, exist_ok=True)

    print(f"Processing folder: {target_folder}")
    pkl_list = find_pkl_files(target_folder)
    if len(pkl_list) == 0:
        print("No expected pkl files found in target folder. Check cams list and filenames.")
        return

    for cam, pkl_path in pkl_list:
        print(f"Processing {pkl_path} ...")
        tensor, meta = process_pkl_downsample_first_mask_oob(pkl_path, sigma_low=sigma_low)
        out_name = f"{cam}_keypoint.tensors.pth"
        out_path = os.path.join(out_subdir, out_name)
        torch.save({'tensor': tensor, 'meta': meta}, out_path)
        print(f"Saved {out_path} tensor shape {tuple(tensor.shape)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="./2dpt",
                        help="Root directory containing triplet folders")
    parser.add_argument('--triplet', type=str, default="(brush, brush, bowl)",
                        help="Triplet folder name under root_dir")
    parser.add_argument('--sequence_name', type=str, default="20230919_036",
                        help="Sequence folder name under triplet")
    parser.add_argument("--out_dir", type=str, default="./n_2dht_oob_mask",
                        help="Base output directory; outputs saved to out_dir/triplet/sequence_name/")
    parser.add_argument("--sigma_low", type=float, default=1.0,
                        help="Desired gaussian sigma on LR heatmap in pixels (default 1.0)")
    parser.add_argument("--blur_factor", type=float, default=0.6,
                        help="(Ignored) kept for CLI compatibility")
    args = parser.parse_args()

    main(args.root_dir, args.triplet, args.sequence_name, args.out_dir,
         sigma_low=args.sigma_low, blur_factor=args.blur_factor)