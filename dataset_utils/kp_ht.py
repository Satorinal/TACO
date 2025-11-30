#!/usr/bin/env python3
"""
Full-mode Gaussian heatmap generation for hand keypoints with pre-lowpass blur + downsample.

Usage example:
  python make_hand_heatmaps_full.py \
    --root_dir /public/home/yuxi/taco \
    --triplet my_triplet_name \
    --sequence_name 20231019_051 \
    --out_dir /path/to/out \
    --sigma_low 1.2 \
    --blur_factor 0.6
"""

import os
import argparse
import pickle
import numpy as np
import cv2
import torch
from tqdm import tqdm

# camera list (per your spec)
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

def make_full_hr_gaussian(center_x, center_y, hr_w, hr_h, sigma_hr):
    """Return full HR gaussian map (hr_h, hr_w) float32."""
    xs = np.arange(0, hr_w, dtype=np.float32)
    ys = np.arange(0, hr_h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    gauss = np.exp(-((xv - center_x) ** 2 + (yv - center_y) ** 2) / (2.0 * sigma_hr ** 2)).astype(np.float32)
    return gauss

def process_pkl_full(pkl_path, sigma_low=1.0, blur_factor=0.6):
    """
    Full-mode processing:
      - Draw full HR gaussian per channel
      - Pre-blur HR map with Gaussian(sigma = blur_factor * sigma_hr)
      - Downsample whole HR -> LR via cv2.INTER_AREA
    Returns:
      tensor (torch.FloatTensor): shape (frames=21, channels=42, H_LR, W_LR)
      meta (dict)
    """
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    if 'right_hand_2d' not in data or 'left_hand_2d' not in data:
        raise KeyError(f"{pkl_path} missing keys 'right_hand_2d'/'left_hand_2d'")

    right = np.asarray(data['right_hand_2d'], dtype=np.float32)  # (81,21,2)
    left  = np.asarray(data['left_hand_2d'], dtype=np.float32)

    assert right.shape[0] == FRAME_COUNT and left.shape[0] == FRAME_COUNT
    assert right.shape[1] == 21 and left.shape[1] == 21

    sigma_hr = sigma_low * S
    gauss_blur_sigma = float(blur_factor * sigma_hr)

    frames_out = len(KEEP_FRAME_IDX)
    channels = 42
    out = np.zeros((frames_out, channels, H_LR, W_LR), dtype=np.float32)

    for fi, frame_idx in enumerate(KEEP_FRAME_IDX):
        ch = 0
        # iterate hands in order: right then left
        for hand in (right, left):
            kp_frame = hand[frame_idx]  # (21,2)
            for k in range(21):
                cx, cy = kp_frame[k]  # (x,y) float
                # check validity
                if np.isnan(cx) or np.isnan(cy) or cx < -100 or cy < -100:
                    # leave zeros
                    ch += 1
                    continue

                # create full HR gaussian
                hr_map = make_full_hr_gaussian(cx, cy, W_HR, H_HR, sigma_hr)  # shape (H_HR, W_HR)

                # pre-blur (antialias) in HR domain
                if gauss_blur_sigma is not None and gauss_blur_sigma > 0.0:
                    # kernel size heuristic
                    ksize = int(max(3, 2 * int(4.0 * gauss_blur_sigma) + 1))
                    hr_map = cv2.GaussianBlur(hr_map, (ksize, ksize), gauss_blur_sigma)

                # downsample HR->LR using INTER_AREA (width,height)
                lr_map = cv2.resize(hr_map, (W_LR, H_LR), interpolation=cv2.INTER_AREA).astype(np.float32)

                # normalize peak to 1 if non-zero
                maxval = lr_map.max()
                if maxval > 0:
                    lr_map = lr_map / maxval
                out[fi, ch] = lr_map
                ch += 1

    out = np.clip(out, 0.0, 1.0)
    tensor = torch.from_numpy(out)  # shape (frames, channels, H, W)
    meta = {
        'orig_size': (W_HR, H_HR),
        'lr_size': (W_LR, H_LR),
        'keep_frames': KEEP_FRAME_IDX,
        'sigma_low': sigma_low,
        'sigma_hr': sigma_hr,
        'gauss_blur_sigma': gauss_blur_sigma,
        'mode': 'full'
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
    """
    Process folder at: root_dir / triplet / sequence_name
    Save outputs into out_dir / triplet / sequence_name / <cam>_keypoint.tensors.pth
    """
    target_folder = os.path.join(root_dir, triplet, sequence_name)
    if not os.path.isdir(target_folder):
        raise FileNotFoundError(f"Target folder not found: {target_folder}")

    # create out subfolder
    out_subdir = os.path.join(out_dir, triplet, sequence_name)
    os.makedirs(out_subdir, exist_ok=True)

    print(f"Processing folder: {target_folder}")
    pkl_list = find_pkl_files(target_folder)
    if len(pkl_list) == 0:
        print("No expected pkl files found in target folder. Check cams list and filenames.")
        return

    for cam, pkl_path in pkl_list:
        print(f"Processing {pkl_path} ...")
        tensor, meta = process_pkl_full(pkl_path, sigma_low=sigma_low, blur_factor=blur_factor)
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
    parser.add_argument("--out_dir", type=str, default="./2dht",
                        help="Base output directory; outputs saved to out_dir/triplet/sequence_name/")
    parser.add_argument("--sigma_low", type=float, default=1.2,
                        help="Desired gaussian sigma on LR heatmap in pixels (default 1.2)")
    parser.add_argument("--blur_factor", type=float, default=0.6,
                        help="Pre-downsample gaussian blur sigma = blur_factor * sigma_hr (default 0.6)")
    args = parser.parse_args()

    main(args.root_dir, args.triplet, args.sequence_name, args.out_dir,
         sigma_low=args.sigma_low, blur_factor=args.blur_factor)