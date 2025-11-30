#!/usr/bin/env python3
"""
Recover HR keypoint coordinates from LR heatmaps and compute errors vs original pkl.

Usage example:
  python recover_keypoints_from_heatmaps.py \
    --root_dir /public/home/yuxi/taco \
    --triplet my_triplet_name \
    --sequence_name 20231019_051 \
    --heatmap_dir /path/to/out \
    --out_dir /path/to/results \
    --method subpixel

Notes:
  - Expects heatmap files at: heatmap_dir/triplet/sequence_name/<cam>_keypoint.tensors.pth
    with keys {'tensor': torch.Tensor, 'meta': dict}
  - Expects original pkl files at: root_dir/triplet/sequence_name/<cam>_2d_joints.pkl
    with keys 'right_hand_2d' and 'left_hand_2d' (shape (81,21,2))
  - Reconstructs LR coords from heatmap channels, then upsamples by S to HR coords.
"""

import os
import argparse
import pickle
import numpy as np
import torch
import csv
from tqdm import tqdm

# camera list must match generation scripts
cams = ["22139946","22139916","22139913","22139911",
        "22139910","22139909","22139905","22070938"]

# constants (must match generation)
W_HR = 832
H_HR = 480
S = 8
W_LR = W_HR // S  # 104
H_LR = H_HR // S  # 60

FRAME_COUNT = 81
KEEP_FRAME_IDX = [0] + [i for i in range(4, FRAME_COUNT, 4)]
assert len(KEEP_FRAME_IDX) == 21

def load_heatmap_file(path):
    d = torch.load(path, map_location='cpu')
    if 'tensor' not in d or 'meta' not in d:
        raise KeyError(f"Invalid heatmap file (missing keys): {path}")
    tensor = d['tensor']  # torch.Tensor or numpy
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.numpy()
    meta = d['meta']
    return tensor, meta

def argmax_coords_from_map(hmap):
    """
    hmap: numpy array shape (H, W), assumed non-negative
    returns (x, y) in LR pixel coords (float: integer indices)
    """
    idx = np.argmax(hmap)
    y, x = divmod(idx, hmap.shape[1])
    return float(x), float(y)

def subpixel_centroid(hmap, px, py, window=3):
    """
    Compute centroid (weighted average) in a (2*window+1) neighborhood around integer px,py.
    px,py are integer center positions (in LR coords)
    Returns (x_centroid, y_centroid) as floats (LR coords).
    """
    H, W = hmap.shape
    x0 = int(round(px))
    y0 = int(round(py))
    x1 = max(0, x0 - window)
    x2 = min(W - 1, x0 + window)
    y1 = max(0, y0 - window)
    y2 = min(H - 1, y0 + window)
    patch = hmap[y1:y2+1, x1:x2+1]
    if patch.size == 0 or patch.sum() == 0:
        return float(px), float(py)
    ys, xs = np.mgrid[y1:y2+1, x1:x2+1]
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)
    w = patch.astype(np.float32)
    x_cent = (w * xs).sum() / (w.sum() + 1e-12)
    y_cent = (w * ys).sum() / (w.sum() + 1e-12)
    return float(x_cent), float(y_cent)

def recover_keypoints_from_tensor(tensor_np, method='argmax', keep_frames=None):
    """
    tensor_np: numpy array shape (F, C=42, H_LR, W_LR)
    method: 'argmax' or 'subpixel'
    keep_frames: list of original frame indices corresponding to each F; if None use KEEP_FRAME_IDX
    Returns:
      rec_lr: numpy array shape (F, 42, 2) with LR coordinates (x_lr, y_lr) or np.nan for missing
    """
    if keep_frames is None:
        keep_frames = KEEP_FRAME_IDX

    F, C, H, W = tensor_np.shape
    assert C == 42 and H == H_LR and W == W_LR
    rec = np.full((F, C, 2), np.nan, dtype=np.float32)

    for fi in range(F):
        for ch in range(C):
            hmap = tensor_np[fi, ch]
            if hmap.max() <= 0:
                # empty map -> missing keypoint
                continue
            x0, y0 = argmax_coords_from_map(hmap)
            if method == 'argmax':
                rec[fi, ch, 0] = x0
                rec[fi, ch, 1] = y0
            elif method == 'subpixel':
                xr, yr = subpixel_centroid(hmap, x0, y0, window=3)
                rec[fi, ch, 0] = xr
                rec[fi, ch, 1] = yr
            else:
                raise ValueError("Unknown method: choose 'argmax' or 'subpixel'")

    return rec  # LR coords

def load_original_pkl(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    if 'right_hand_2d' not in data or 'left_hand_2d' not in data:
        raise KeyError(f"{pkl_path} missing keys 'right_hand_2d'/'left_hand_2d'")
    right = np.asarray(data['right_hand_2d'], dtype=np.float32)  # (81,21,2)
    left  = np.asarray(data['left_hand_2d'], dtype=np.float32)
    return right, left

def compute_errors(rec_hr, orig_hr, keep_frames):
    """
    rec_hr: (F, 42, 2) recovered HR coords (x_hr, y_hr) or nan
    orig_hr: tuple (right, left) each shape (81,21,2)
    keep_frames: list of original indices mapping rec frames to orig frames
    Returns:
      errors: list of dict rows: {cam, frame_idx, ch, kp_idx, x_orig, y_orig, x_rec, y_rec, l2}
    """
    right, left = orig_hr
    rows = []
    F, C, _ = rec_hr.shape
    assert C == 42
    for fi in range(F):
        frame_idx = keep_frames[fi]
        for ch in range(C):
            hand = 0 if ch < 21 else 1
            kp_idx = ch if ch < 21 else ch - 21
            orig = right[frame_idx, kp_idx] if hand == 0 else left[frame_idx, kp_idx]
            ox, oy = orig[0], orig[1]
            # check orig validity
            if np.isnan(ox) or np.isnan(oy) or ox < -100 or oy < -100:
                # missing in original, skip
                continue
            rec_xy = rec_hr[fi, ch]  # HR coords or nan
            if np.isnan(rec_xy).any():
                l2 = np.nan
                rx, ry = np.nan, np.nan
            else:
                rx, ry = float(rec_xy[0]), float(rec_xy[1])
                l2 = float(np.linalg.norm([rx - ox, ry - oy]))
            rows.append({
                'frame_idx': int(frame_idx),
                'ch': int(ch),
                'hand': int(hand),
                'kp_idx': int(kp_idx),
                'x_orig': float(ox),
                'y_orig': float(oy),
                'x_rec': rx if not np.isnan(rx) else '',
                'y_rec': ry if not np.isnan(ry) else '',
                'l2': l2 if not np.isnan(l2) else ''
            })
    return rows

def find_heatmap_files(folder):
    files = []
    for cam in cams:
        fname = f"{cam}_keypoint.tensors.pth"
        p = os.path.join(folder, fname)
        if os.path.isfile(p):
            files.append((cam, p))
        else:
            print(f"Warning: heatmap file not found: {p}")
    return files

def main(root_dir, triplet, sequence_name, heatmap_dir, out_dir,
         method='subpixel', verbose=True):
    """
    heatmap_dir: base folder where heatmap outputs are saved (out_dir from generator)
    out_dir: where to save CSV results (different from heatmap_dir is fine)
    """
    heatmap_folder = os.path.join(heatmap_dir, triplet, sequence_name)
    orig_folder = os.path.join(root_dir, triplet, sequence_name)
    if not os.path.isdir(heatmap_folder):
        raise FileNotFoundError(f"Heatmap folder not found: {heatmap_folder}")
    if not os.path.isdir(orig_folder):
        raise FileNotFoundError(f"Original pkl folder not found: {orig_folder}")

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{triplet}_{sequence_name}_recover_errors.csv")

    heatmap_list = find_heatmap_files(heatmap_folder)
    if len(heatmap_list) == 0:
        print("No heatmap files found. Exiting.")
        return

    all_rows = []
    per_cam_stats = {}

    for cam, hm_path in heatmap_list:
        if verbose:
            print(f"Processing heatmap {hm_path} ...")
        tensor_np, meta = load_heatmap_file(hm_path)
        # meta may provide keep_frames
        keep_frames = meta.get('keep_frames', KEEP_FRAME_IDX)
        if isinstance(keep_frames, (list, tuple)):
            keep_frames = list(keep_frames)
        else:
            # sometimes saved as numpy array
            keep_frames = [int(x) for x in keep_frames]

        rec_lr = recover_keypoints_from_tensor(tensor_np, method=method, keep_frames=keep_frames)  # (F,42,2)
        # upsample LR -> HR by multiplying by S
        rec_hr = rec_lr.copy()
        rec_hr[..., 0] = rec_hr[..., 0] * S
        rec_hr[..., 1] = rec_hr[..., 1] * S

        # load original pkl for this cam
        pkl_path = os.path.join(orig_folder, f"{cam}_2d_joints.pkl")
        if not os.path.isfile(pkl_path):
            print(f"Warning: original pkl not found for cam {cam}: {pkl_path}; skipping.")
            continue
        orig_right, orig_left = load_original_pkl(pkl_path)

        rows = compute_errors(rec_hr, (orig_right, orig_left), keep_frames)
        # annotate cam
        for r in rows:
            r['cam'] = cam
        all_rows.extend(rows)

        # compute stats for this cam
        l2s = [r['l2'] for r in rows if r['l2'] != '' and not np.isnan(r['l2'])]
        if len(l2s) > 0:
            mean = float(np.mean(l2s))
            std = float(np.std(l2s))
        else:
            mean = float('nan')
            std = float('nan')
        per_cam_stats[cam] = {'mean_l2': mean, 'std_l2': std, 'count': len(l2s)}
        if verbose:
            print(f"Cam {cam}: mean L2 error = {mean:.3f} px (HR), std = {std:.3f}, valid_count={len(l2s)}")

    # write CSV
    fieldnames = ['cam', 'frame_idx', 'ch', 'hand', 'kp_idx', 'x_orig', 'y_orig', 'x_rec', 'y_rec', 'l2']
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            # ensure keys present
            outrow = {k: row.get(k, '') for k in fieldnames}
            writer.writerow(outrow)

    # print overall stats
    all_l2 = [r['l2'] for r in all_rows if r['l2'] != '' and not np.isnan(r['l2'])]
    if len(all_l2) > 0:
        print(f"Overall mean L2 error: {np.mean(all_l2):.3f} px, std: {np.std(all_l2):.3f}, count: {len(all_l2)}")
    else:
        print("No valid errors computed (no matching original keypoints found).")

    print(f"Saved per-keypoint errors to {csv_path}")
    # also save per_cam_stats
    stats_path = os.path.join(out_dir, f"{triplet}_{sequence_name}_recover_stats.txt")
    with open(stats_path, 'w') as sf:
        for cam, s in per_cam_stats.items():
            sf.write(f"{cam}: mean_l2={s['mean_l2']}, std_l2={s['std_l2']}, count={s['count']}\n")
    print(f"Saved per-cam stats to {stats_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="./2dpt",
                        help="Root directory containing triplet folders (original pkls)")
    parser.add_argument('--triplet', type=str, default="(brush, brush, bowl)",
                        help="Triplet folder name under root_dir")
    parser.add_argument('--sequence_name', type=str, default="20230919_036",
                        help="Sequence folder name under triplet")
    parser.add_argument("--heatmap_dir", type=str, default="./n_2dht",
                        help="Base directory where heatmap tensors are stored (out_dir from generator)")
    parser.add_argument("--out_dir", type=str, default="./recover_results",
                        help="Directory to save error CSV and stats")
    parser.add_argument("--method", type=str, default='subpixel', choices=['argmax', 'subpixel'],
                        help="Recovery method: 'argmax' (integer) or 'subpixel' (centroid in local window)")
    args = parser.parse_args()

    main(args.root_dir, args.triplet, args.sequence_name, args.heatmap_dir, args.out_dir,
         method=args.method)