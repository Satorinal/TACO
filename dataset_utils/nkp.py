#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Process all *_2d_joints.pkl under a single triplet/sequence directory and
generate normalized (sum==1) point heatmaps on downsampled grid. Save visualizations
using a matplotlib colormap.

Usage:
    python gen_keypoint_heatmaps_single_colormap.py --root /path/to/root --triplet TTT --sequence SSS

Outputs under ./n2d/<triplet>/<sequence>:
  {cam}_keypoint.tensors.pth   # torch tensor shape (42,21,60,104)
  ht/<point_idx+1>/ht_frame<frame_idx>.png  # colored heatmaps (viridis by default)
"""

import os
import glob
import pickle
import argparse
from tqdm import tqdm
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib

# choose colormap here (e.g., 'viridis', 'jet', 'hot', 'magma')
CMAP = 'viridis'

# gaussian cache
_gaussians = {}

def make_gaussian_kernel(sigma):
    """Return a 2D gaussian kernel (size = 6*sigma+1) with center value = 1."""
    tmp_size = int(3 * sigma)
    size = 2 * tmp_size + 1
    key = (sigma, size)
    if key in _gaussians:
        return _gaussians[key]
    tx = np.arange(0, size, 1, np.float32)
    ty = tx[:, np.newaxis]
    x0 = y0 = size // 2
    g = np.exp(- ((tx - x0) ** 2 + (ty - y0) ** 2) / (2 * sigma ** 2)).astype(np.float32)
    _gaussians[key] = g
    return g

def draw_normalized_gaussian(H, W, cx, cy, sigma=2.0):
    """
    Create a single-channel heatmap (H,W) with a gaussian centered at (cx,cy) (float coords),
    then normalize so that the sum of all pixels equals 1. If center is completely outside,
    returns all-zero array.
    """
    tmp_size = int(3 * sigma)
    size = 2 * tmp_size + 1

    # bounding box in image coords
    x1 = int(np.floor(cx - tmp_size))
    y1 = int(np.floor(cy - tmp_size))
    x2 = int(np.floor(cx + tmp_size + 1))
    y2 = int(np.floor(cy + tmp_size + 1))

    if x1 >= W or y1 >= H or x2 < 0 or y2 < 0:
        return np.zeros((H, W), dtype=np.float32)

    g = make_gaussian_kernel(sigma)

    # gaussian indices to use
    g_x_min = max(0, -x1)
    g_y_min = max(0, -y1)
    g_x_max = min(x2, W) - x1
    g_y_max = min(y2, H) - y1

    img_x_min = max(0, x1)
    img_x_max = min(x2, W)
    img_y_min = max(0, y1)
    img_y_max = min(y2, H)

    canvas = np.zeros((H, W), dtype=np.float32)
    patch = g[g_y_min:g_y_max, g_x_min:g_x_max]

    canvas[img_y_min:img_y_max, img_x_min:img_x_max] = patch

    s = canvas.sum()
    if s > 0:
        canvas /= s
    return canvas

def save_colormap_image(array2d, save_path, cmap_name=CMAP):
    """
    Save a 2D float array (0..1 preferred but any) as a colored image using matplotlib colormap.
    array2d: numpy array HxW
    """
    # Normalize for better visualization (0..1)
    a = array2d.copy()
    a_min = a.min()
    a = a - a_min
    a_max = a.max()
    if a_max > 0:
        a = a / a_max
    else:
        a = np.clip(a, 0.0, 1.0)

    cmap = matplotlib.cm.get_cmap(cmap_name)
    colored = cmap(a)[:, :, :3]  # H x W x 3, values 0..1
    colored_uint8 = (colored * 255).astype(np.uint8)
    im = Image.fromarray(colored_uint8)
    im.save(save_path)

def process_single_sequence(root, triplet, sequence, out_base="./n2d", sigma=2.0, orig_H=480, orig_W=832, downsample=8):
    """
    Process all *_2d_joints.pkl under root/<triplet>/<sequence> and save outputs into out_base/<triplet>/<sequence>
    Returns list of saved tensor paths.
    """
    target_dir = os.path.join(root, triplet, sequence)
    if not os.path.isdir(target_dir):
        raise FileNotFoundError(f"Directory not found: {target_dir}")

    pattern = os.path.join(target_dir, "*_2d_joints.pkl")
    pkl_list = sorted(glob.glob(pattern))
    if len(pkl_list) == 0:
        print("No pkls found in", target_dir)
        return []

    H2 = orig_H // downsample
    W2 = orig_W // downsample

    out_dir = os.path.join(out_base, triplet, sequence)
    os.makedirs(out_dir, exist_ok=True)
    ht_base = os.path.join(out_dir, 'ht')
    os.makedirs(ht_base, exist_ok=True)

    saved_paths = []

    for pkl_path in tqdm(pkl_list, desc="processing pkls"):
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        if 'right_hand_2d' not in data or 'left_hand_2d' not in data:
            print("Skipping (missing keys):", pkl_path)
            continue

        right = np.array(data['right_hand_2d'])  # expect (81,21,2)
        left = np.array(data['left_hand_2d'])

        if right.ndim != 3 or left.ndim != 3:
            print("Skipping (bad shape):", pkl_path, right.shape, left.shape)
            continue

        # select frames 0,4,8,... (total 21 frames)
        frame_indices = list(range(0, right.shape[0], 4))[:21]
        if len(frame_indices) != 21:
            frame_indices = np.linspace(0, right.shape[0]-1, 21, dtype=int).tolist()

        right_sel = right[frame_indices]  # (21,21,2)
        left_sel = left[frame_indices]    # (21,21,2)

        # downsample coords (float)
        right_ds = right_sel.astype(np.float32) / float(downsample)
        left_ds = left_sel.astype(np.float32) / float(downsample)

        # merge: (21,42,2) with left first
        merged = np.concatenate([left_ds, right_ds], axis=1)
        F = merged.shape[0]
        C = merged.shape[1]

        # prepare per-point folders for visualization
        for p in range(1, C+1):
            os.makedirs(os.path.join(ht_base, str(p)), exist_ok=True)

        # heatmaps array (C, F, H2, W2)
        heatmaps = np.zeros((C, F, H2, W2), dtype=np.float32)

        for fi in range(F):
            for pi in range(C):
                x, y = merged[fi, pi]  # x: horizontal [0..W2), y: vertical [0..H2)
                if np.isnan(x) or np.isnan(y):
                    continue
                # generate normalized gaussian (sum==1)
                cmap = draw_normalized_gaussian(H2, W2, x, y, sigma=sigma)
                heatmaps[pi, fi] = cmap

                # save visualization as colored heatmap using colormap
                save_path = os.path.join(ht_base, str(pi+1), f"ht_frame{fi}.png")
                save_colormap_image(cmap, save_path, cmap_name=CMAP)

        heatmaps_t = torch.from_numpy(heatmaps)  # (C, F, H, W)

        cam_basename = os.path.basename(pkl_path)
        cam_prefix = cam_basename.replace("_2d_joints.pkl", "")
        save_name = f"{cam_prefix}_keypoint.tensors.pth"
        save_path = os.path.join(out_dir, save_name)
        torch.save(heatmaps_t, save_path)
        saved_paths.append(save_path)

    return saved_paths



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default="./ts2d", help="root folder")
    parser.add_argument('--triplet', type=str, default="(pour in some, teapot, kettle)", help="triplet folder name under root")
    parser.add_argument('--sequence', type=str, default="20231031_110", help="sequence folder name under triplet")
    parser.add_argument('--out', type=str, default="./n2d", help="output base dir")
    parser.add_argument('--sigma', type=float, default=12.0, help="sigma on downsampled grid")
    parser.add_argument('--orig_h', type=int, default=480)
    parser.add_argument('--orig_w', type=int, default=832)
    parser.add_argument('--down', type=int, default=8)
    args = parser.parse_args()

    paths = process_single_sequence(args.root, args.triplet, args.sequence,
                                    out_base=args.out, sigma=args.sigma,
                                    orig_H=args.orig_h, orig_W=args.orig_w, downsample=args.down)
    print("Saved tensors:", paths)