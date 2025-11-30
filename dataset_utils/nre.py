#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Recover HR keypoint coordinates from saved LR heatmap tensor files.

Usage:
    python recover_keypoints_from_heatmaps.py --tensor /path/to/{cam}_keypoint.tensors.pth \
        --out ./recovered --hr_h 480 --hr_w 832 --scale 8

Outputs:
  ./recovered/<cam>_keypoint_recovered.csv   # CSV of recovered points: point_idx, frame_idx, x_hr, y_hr
  ./recovered/vis/frame_<frame_idx>.png      # visualization per frame with all points drawn
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from tqdm import tqdm
import csv
import math

def load_heatmap_tensor(path):
    t = torch.load(path, map_location='cpu')
    # Expect shape (C, F, H, W)
    if not isinstance(t, torch.Tensor):
        raise ValueError("Loaded file is not a torch Tensor")
    arr = t.to(torch.float32).numpy().astype(np.float32)
    print(arr.shape)
    print(arr[0].shape)
    arr = arr[0]
    return arr

def weighted_centroid_subpixel(heatmap, win=3):
    """
    Compute a subpixel coordinate (x, y) from a single-channel 2D heatmap using
    weighted centroid around the peak. Returns (x, y) where x is horizontal (cols), y is vertical (rows).
    If heatmap is all zeros, returns (np.nan, np.nan).

    Parameters:
      heatmap: 2D numpy array (H, W)
      win: window size (odd), e.g., 3 or 5. We'll use centered window around integer peak.
    """
    H, W = heatmap.shape
    if heatmap.sum() == 0:
        return (np.nan, np.nan)

    # integer peak
    idx = np.argmax(heatmap)
    r0 = int(idx // W)
    c0 = int(idx % W)

    half = win // 2
    r1 = max(0, r0 - half)
    r2 = min(H, r0 + half + 1)
    c1 = max(0, c0 - half)
    c2 = min(W, c0 + half + 1)

    patch = heatmap[r1:r2, c1:c2]
    if patch.size == 0 or patch.sum() == 0:
        return (c0, r0)

    # coordinates within patch
    rr, cc = np.meshgrid(np.arange(r1, r2), np.arange(c1, c2), indexing='ij')
    weights = patch
    sumw = weights.sum()
    y_sub = (weights * rr).sum() / sumw
    x_sub = (weights * cc).sum() / sumw
    return (x_sub, y_sub)

def recover_points_from_tensor(arr, hr_h=480, hr_w=832, scale=8, method='centroid', win=3):
    """
    arr: numpy array shape (C, F, H_lr, W_lr)
    method: 'argmax' or 'centroid' (centroid is recommended)
    win: window size used for centroid

    returns:
      recovered: numpy array shape (C, F, 2) with HR coordinates (x_hr, y_hr)
    """
    C, F, H_lr, W_lr = arr.shape
    recovered = np.full((C, F, 2), np.nan, dtype=np.float32)

    for ci in range(C):
        for fi in range(F):
            hm = arr[ci, fi]
            if np.all(hm == 0):
                recovered[ci, fi] = (np.nan, np.nan)
                continue
            if method == 'argmax':
                idx = np.argmax(hm)
                r = idx // W_lr
                c = idx % W_lr
                # map to HR: multiply by scale and add center offset
                # map pixel (c, r) in LR to HR pixel coordinate approximately:
                # choose x_hr = c * scale + (scale-1)/2.0
                x_hr = float(c) * scale + (scale - 1) / 2.0
                y_hr = float(r) * scale + (scale - 1) / 2.0
                recovered[ci, fi] = (x_hr, y_hr)
            else:
                x_sub, y_sub = weighted_centroid_subpixel(hm, win=win)
                if math.isnan(x_sub) or math.isnan(y_sub):
                    recovered[ci, fi] = (np.nan, np.nan)
                else:
                    x_hr = float(x_sub) * scale + (scale - 1) / 2.0
                    y_hr = float(y_sub) * scale + (scale - 1) / 2.0
                    recovered[ci, fi] = (x_hr, y_hr)
    return recovered

def visualize_frames(recovered, out_dir, hr_h=480, hr_w=832, left_count=21, point_radius=3, font_path=None):
    """
    recovered: (C, F, 2) HR coords
    Saves one image per frame with all points drawn. Points 0..left_count-1 are left hand (draw in one color),
    points left_count.. are right hand (another color).
    """
    C, F, _ = recovered.shape
    os.makedirs(out_dir, exist_ok=True)

    # choose colors
    left_color = (255, 0, 0)   # red
    right_color = (0, 255, 0)  # green
    number_color = (255, 255, 255)  # white for text

    # font for indices if available
    font = None
    if font_path and os.path.exists(font_path):
        try:
            from PIL import ImageFont
            font = ImageFont.truetype(font_path, size=12)
        except Exception:
            font = None

    for fi in range(F):
        # create blank white background
        img = Image.new('RGB', (hr_w, hr_h), color=(30, 30, 30))
        draw = ImageDraw.Draw(img)

        for ci in range(C):
            x, y = recovered[ci, fi]
            if np.isnan(x) or np.isnan(y):
                continue
            # draw circle
            xy = (x - point_radius, y - point_radius, x + point_radius, y + point_radius)
            if ci < left_count:
                draw.ellipse(xy, fill=left_color, outline=None)
            else:
                draw.ellipse(xy, fill=right_color, outline=None)
            # draw index number near point (offset)
            txt = str(ci + 1)
            tx = x + point_radius + 1
            ty = y - point_radius - 1
            if font:
                draw.text((tx, ty), txt, fill=number_color, font=font)
            else:
                draw.text((tx, ty), txt, fill=number_color)
        save_path = os.path.join(out_dir, f"frame_{fi:03d}.png")
        img.save(save_path)

def save_recovered_csv(recovered, out_csv_path):
    """
    Save CSV with columns: point_idx (1..C), frame_idx (0..F-1), x_hr, y_hr
    """
    C, F, _ = recovered.shape
    with open(out_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['point_idx', 'frame_idx', 'x_hr', 'y_hr'])
        for ci in range(C):
            for fi in range(F):
                x, y = recovered[ci, fi]
                if np.isnan(x) or np.isnan(y):
                    writer.writerow([ci+1, fi, '', ''])
                else:
                    writer.writerow([ci+1, fi, float(x), float(y)])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--tensor', type=str, default="/public/home/yuxi/P2/scripts/wan2.1_fun/samples/of4/00000001_kp.tensors.pth", help="path to {cam}_keypoint.tensors.pth")
    parser.add_argument('--out', type=str, default='./r2d3', help="output directory")
    parser.add_argument('--hr_h', type=int, default=480)
    parser.add_argument('--hr_w', type=int, default=832)
    parser.add_argument('--scale', type=int, default=8, help="upscale factor from LR to HR")
    parser.add_argument('--method', type=str, default='centroid', choices=['centroid', 'argmax'])
    parser.add_argument('--win', type=int, default=3, help="window size for centroid (odd)")
    parser.add_argument('--left_count', type=int, default=21, help="number of left-hand keypoints (first channels)")
    parser.add_argument('--font', type=str, default=None, help="optional path to TTF font for labels")
    args = parser.parse_args()

    tensor_path = args.tensor
    out_base = args.out
    os.makedirs(out_base, exist_ok=True)

    arr = load_heatmap_tensor(tensor_path)  # (C, F, H, W)
    C, F, H_lr, W_lr = arr.shape
    print("Loaded heatmaps:", arr.shape)

    recovered = recover_points_from_tensor(arr, hr_h=args.hr_h, hr_w=args.hr_w, scale=args.scale, method=args.method, win=args.win)

    # Save CSV
    base = os.path.splitext(os.path.basename(tensor_path))[0]
    csv_path = os.path.join(out_base, f"{base}_recovered.csv")
    save_recovered_csv(recovered, csv_path)
    print("Saved CSV:", csv_path)

    # Visualize per-frame images (HR)
    vis_dir = os.path.join(out_base, 'vis')
    visualize_frames(recovered, vis_dir, hr_h=args.hr_h, hr_w=args.hr_w, left_count=args.left_count, font_path=args.font)
    print("Saved visualizations in:", vis_dir)

    print("Done.")