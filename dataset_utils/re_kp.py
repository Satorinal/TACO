#!/usr/bin/env python3
"""
Recover keypoint centers from LR heatmaps by upsampling + 3x3 quadratic subpixel fit,
and compare with GT coordinates in original pkl.

Usage examples:
  # single pth file
  python recover_keypoints_from_lr.py --pth_file /path/to/22139905_keypoint.tensors.pth \
    --pkl_dir /public/home/yuxi/taco/my_triplet/20231019_051 --out_dir ./recovery --vis

  # or process all pth files in a folder
  python recover_keypoints_from_lr.py --pth_dir /path/to/out/my_triplet/20231019_051 \
    --pkl_dir /public/home/yuxi/taco/my_triplet/20231019_051 --out_dir ./recovery
"""

import os
import argparse
import numpy as np
import cv2
import torch
import pickle
from tqdm import tqdm

# constants must match generation script
W_HR = 832
H_HR = 480
W_LR = 104
H_LR = 60
S = 8
KEEP_FRAME_IDX = [0] + [i for i in range(4, 81, 4)]  # 21 frames
CHANNELS = 42

def quadratic_subpixel_offset(patch):
    """
    Fit z = a x^2 + b y^2 + c xy + d x + e y + f over 3x3 patch centered at (1,1) indices.
    patch: np.array shape (3,3)
    Returns dx, dy (float) offsets relative to center pixel.
    If ill-conditioned or unreasonable, return (0.0, 0.0).
    """
    if patch.shape != (3,3):
        return 0.0, 0.0
    # build A (9x6) and b (9)
    coords = []
    vals = []
    for yi in range(3):
        for xi in range(3):
            x = xi - 1  # -1,0,1
            y = yi - 1
            coords.append([x*x, y*y, x*y, x, y, 1.0])
            vals.append(patch[yi, xi])
    A = np.array(coords, dtype=np.float64)
    b = np.array(vals, dtype=np.float64)
    # least squares
    try:
        p, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return 0.0, 0.0
    a, b_, c, d, e, f = p
    M = np.array([[2*a, c],
                  [c, 2*b_]], dtype=np.float64)
    rhs = -np.array([d, e], dtype=np.float64)
    det = np.linalg.det(M)
    if abs(det) < 1e-6:
        return 0.0, 0.0
    try:
        sol = np.linalg.solve(M, rhs)
    except Exception:
        return 0.0, 0.0
    dx, dy = sol[0], sol[1]
    # sanity clamp
    if abs(dx) > 1.5 or abs(dy) > 1.5:
        return 0.0, 0.0
    return float(dx), float(dy)

def recover_from_pth(pth_path, pkl_dir=None, out_dir="./recovery", upsample_method='bicubic', vis=False):
    """
    Recover coordinates from one .pth file (produced by generation script),
    compare to GT from pkl_dir (required).
    Saves results to out_dir/<cam>_recovery.npz and optional visualizations.
    """
    data = torch.load(pth_path, map_location='cpu')
    if 'tensor' not in data or 'meta' not in data:
        raise ValueError("pth file must contain {'tensor', 'meta'}")
    tensor = data['tensor'].numpy()  # shape (frames, channels, H_LR, W_LR)

    first_frame_first_channel = tensor[0, 0]  # shape (H_LR, W_LR)
    max_value = np.max(first_frame_first_channel)
    min_value = np.min(first_frame_first_channel)
    mean_value = np.mean(first_frame_first_channel)

    print(f"First frame, first channel statistics:")
    print(f"Max: {max_value}, Min: {min_value}, Mean: {mean_value}")

    meta = data['meta']
    frames, channels, H_lr, W_lr = tensor.shape
    assert frames == len(KEEP_FRAME_IDX) and channels == CHANNELS
    # parse cam name from filename
    base = os.path.basename(pth_path)
    cam = base.split('_')[0]
    # load GT pkl
    if pkl_dir is None:
        raise ValueError("pkl_dir must be specified to compare with GT pkl")
    pkl_name = f"{cam}_2d_joints.pkl"
    pkl_path = os.path.join(pkl_dir, pkl_name)
    if not os.path.isfile(pkl_path):
        raise FileNotFoundError(f"GT pkl not found: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        gt = pickle.load(f)
    if 'right_hand_2d' not in gt or 'left_hand_2d' not in gt:
        raise KeyError("GT pkl missing right_hand_2d/left_hand_2d")
    right = np.asarray(gt['right_hand_2d'], dtype=np.float32)  # (81,21,2)
    left  = np.asarray(gt['left_hand_2d'], dtype=np.float32)
    # build GT array for KEEP_FRAME_IDX, channels ordering same as tensor (right then left)
    gt_coords = np.zeros((frames, channels, 2), dtype=np.float32)
    for fi, frame_idx in enumerate(KEEP_FRAME_IDX):
        ch = 0
        for hand in (right, left):
            kp_frame = hand[frame_idx]  # (21,2)
            for k in range(21):
                gt_coords[fi, ch, 0] = kp_frame[k, 0]  # x
                gt_coords[fi, ch, 1] = kp_frame[k, 1]  # y
                ch += 1

    # upsample each LR map to HR and find peak+subpixel
    recovered = np.zeros_like(gt_coords)  # (frames, channels, 2)
    errors = np.zeros((frames, channels), dtype=np.float32)

    # choose cv2 interpolation
    if upsample_method == 'bicubic':
        interp_flag = cv2.INTER_CUBIC
    elif upsample_method == 'lanczos':
        interp_flag = cv2.INTER_LANCZOS4
    else:
        interp_flag = cv2.INTER_CUBIC

    # optional create vis dir
    vis_dir = None
    if vis:
        vis_dir = os.path.join(out_dir, "vis", os.path.splitext(base)[0])
        os.makedirs(vis_dir, exist_ok=True)

    for fi in range(frames):
        for ch in range(channels):
            lr_map = tensor[fi, ch]  # shape (H_lr, W_lr)
            # sanity normalize
            if lr_map.max() > 0:
                lr_map = lr_map / lr_map.max()
            # upsample to HR
            hr_map = cv2.resize(lr_map, (W_HR, H_HR), interpolation=interp_flag).astype(np.float32)
            # find integer peak
            idx = np.unravel_index(np.argmax(hr_map), hr_map.shape)
            iy, ix = int(idx[0]), int(idx[1])  # row, col
            # extract 3x3 patch around peak (handle borders)
            if iy - 1 < 0 or iy + 1 >= H_HR or ix - 1 < 0 or ix + 1 >= W_HR:
                dx, dy = 0.0, 0.0
            else:
                patch = hr_map[iy-1:iy+2, ix-1:ix+2]
                dx, dy = quadratic_subpixel_offset(patch)
            # note: dx,dy are in pixels relative to center; x increases to right, y increases downward
            x_hat = ix + dx
            y_hat = iy + dy
            recovered[fi, ch, 0] = x_hat
            recovered[fi, ch, 1] = y_hat
            # compute error if GT valid
            gtx = gt_coords[fi, ch, 0]
            gty = gt_coords[fi, ch, 1]
            if np.isnan(gtx) or np.isnan(gty) or gtx < -100 or gty < -100:
                errors[fi, ch] = np.nan
            else:
                errors[fi, ch] = float(np.linalg.norm([x_hat - gtx, y_hat - gty]))

            # optional visualization: save few examples per frame/channel
            if vis and (fi % 5 == 0) and (ch < 6):  # sample: every 5 frames, first 6 channels
                vis_im = cv2.cvtColor((cv2.resize(lr_map, (W_HR, H_HR), interpolation=cv2.INTER_LINEAR)*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                # draw GT as green circle, recovered as red cross
                if not (np.isnan(gtx) or np.isnan(gty) or gtx < -100 or gty < -100):
                    cv2.circle(vis_im, (int(round(gtx)), int(round(gty))), 5, (0,255,0), 1)
                cv2.drawMarker(vis_im, (int(round(x_hat)), int(round(y_hat))), (0,0,255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=8, thickness=1)
                fname = os.path.join(vis_dir, f"frame{fi:02d}_ch{ch:02d}.png")
                cv2.imwrite(fname, vis_im)

    # compute stats ignoring NaNs
    valid_mask = ~np.isnan(errors)
    valid_vals = errors[valid_mask]
    if valid_vals.size > 0:
        mean_err = float(np.nanmean(valid_vals))
        std_err = float(np.nanstd(valid_vals))
        max_err = float(np.nanmax(valid_vals))
    else:
        mean_err = std_err = max_err = float('nan')

    stats = {'mean': mean_err, 'std': std_err, 'max': max_err, 'num_valid': int(np.sum(valid_mask))}

    # save outputs
    os.makedirs(out_dir, exist_ok=True)
    out_base = os.path.splitext(os.path.basename(pth_path))[0]
    save_path = os.path.join(out_dir, f"{out_base}_recovery.npz")
    np.savez_compressed(save_path,
                        recovered=recovered,
                        gt_coords=gt_coords,
                        errors=errors,
                        stats=stats,
                        keep_frames=np.array(KEEP_FRAME_IDX))
    print(f"Saved recovery results to {save_path}. Stats: mean={mean_err:.4f}, std={std_err:.4f}, max={max_err:.4f}")
    if vis:
        print(f"Saved visualizations to {vis_dir}")

    return save_path, stats

def batch_process(pth_dir=None, pth_file=None, pkl_dir=None, out_dir="./recovery", upsample_method='bicubic', vis=False):
    if pth_file is not None:
        return recover_from_pth(pth_file, pkl_dir=pkl_dir, out_dir=out_dir, upsample_method=upsample_method, vis=vis)
    if pth_dir is not None:
        files = [os.path.join(pth_dir, f) for f in os.listdir(pth_dir) if f.endswith('_keypoint.tensors.pth')]
        results = {}
        for p in files:
            res = recover_from_pth(p, pkl_dir=pkl_dir, out_dir=out_dir, upsample_method=upsample_method, vis=vis)
            results[os.path.basename(p)] = res[1]  # stats
        return results
    raise ValueError("Either pth_file or pth_dir must be specified")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth_file", type=str, default=None, help="Single .pth file to recover")
    parser.add_argument("--pth_dir", type=str, default="/public/home/yuxi/TACO/dataset_utils/2dht/(brush, brush, bowl)/20230919_036", help="Directory containing multiple .pth files (pattern *_keypoint.tensors.pth)")
    parser.add_argument("--pkl_dir", type=str, default="/public/home/yuxi/TACO/dataset_utils/2dpt/(brush, brush, bowl)/20230919_036", help="Directory containing original pkl files (the folder root_dir/triplet/sequence_name)")
    parser.add_argument("--out_dir", type=str, default="./reco", help="Directory to save recovery outputs")
    parser.add_argument("--upsample_method", type=str, default="bicubic", choices=['bicubic','lanczos'], help="Interpolation for upsampling")
    parser.add_argument("--vis", action='store_true', help="Save visualization samples")
    args = parser.parse_args()

    results = batch_process(pth_dir=args.pth_dir, pth_file=args.pth_file, pkl_dir=args.pkl_dir,
                            out_dir=args.out_dir, upsample_method=args.upsample_method, vis=args.vis)
    print("Done.")