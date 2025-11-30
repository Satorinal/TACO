#!/usr/bin/env python3
"""
Print contents of a recovery .npz file (recovered, gt_coords, errors, stats).
By default prints frame 0 (first kept frame). You can select frame index 0..20.

Usage:
  python print_recovery_npz.py --npz_file ./recovery/22139905_keypoint.tensors_recovery.npz
"""
import argparse
import numpy as np

CHANNELS = 42

def print_frame_info(npz_path, frame_idx=0, only_large=False, thresh=2.0, only_channels=None):
    data = np.load(npz_path, allow_pickle=True)
    keys = list(data.keys())
    print(f"Loaded: {npz_path}")
    print("Keys:", keys)
    if 'stats' in data:
        print("Overall stats:", data['stats'].tolist() if hasattr(data['stats'], 'tolist') else data['stats'])
    if 'keep_frames' in data:
        print("Keep frames indices (original):", data['keep_frames'].tolist())

    recovered = data['recovered']    # shape (frames, channels, 2)
    gt = data['gt_coords']           # shape (frames, channels, 2)
    errors = data['errors']          # shape (frames, channels)

    frames = recovered.shape[0]
    if frame_idx < 0 or frame_idx >= frames:
        raise ValueError(f"frame_idx out of range [0, {frames-1}]")

    print(f"\nPrinting info for kept-frame index {frame_idx} (this corresponds to original frame {data.get('keep_frames', ['?'])[frame_idx]})")
    print("Columns: channel | hand | gt_x, gt_y | rec_x, rec_y | error_px")
    print("-" * 80)

    for ch in range(recovered.shape[1]):
        if only_channels is not None and ch not in only_channels:
            continue
        gt_x, gt_y = float(gt[frame_idx, ch, 0]), float(gt[frame_idx, ch, 1])
        rec_x, rec_y = float(recovered[frame_idx, ch, 0]), float(recovered[frame_idx, ch, 1])
        err = errors[frame_idx, ch]
        # handle NaN GT
        gt_valid = not (np.isnan(gt_x) or np.isnan(gt_y) or gt_x < -100 or gt_y < -100)
        if only_large:
            if np.isnan(err) or err <= thresh:
                continue
        hand = 'R' if ch < 21 else 'L'
        kp_idx = ch if ch < 21 else ch - 21
        if not gt_valid:
            gt_str = "INVALID"
            err_str = "NaN"
        else:
            gt_str = f"({gt_x:.2f}, {gt_y:.2f})"
            err_str = f"{err:.3f}"
        rec_str = f"({rec_x:.2f}, {rec_y:.2f})"
        print(f"ch {ch:02d} [{hand}{kp_idx:02d}]  GT: {gt_str:18s}  REC: {rec_str:18s}  ERR: {err_str:>6s}")

    print("-" * 80)
    # summary for the frame
    frame_errors = errors[frame_idx]
    valid_mask = ~np.isnan(frame_errors)
    if valid_mask.any():
        vals = frame_errors[valid_mask]
        print(f"Frame {frame_idx} error summary: mean={float(np.nanmean(vals)):.4f}, std={float(np.nanstd(vals)):.4f}, max={float(np.nanmax(vals)):.4f}, valid_count={int(valid_mask.sum())}/{len(frame_errors)}")
    else:
        print("No valid errors for this frame.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz_file", type=str, default="/public/home/yuxi/TACO/dataset_utils/reco/22070938_keypoint.tensors_recovery.npz", help="Path to recovery .npz file")
    parser.add_argument("--frame", type=int, default=0, help="Index of kept-frame to print (0..20)")
    parser.add_argument("--only_large", action='store_true', help="Only print channels with error > thresh")
    parser.add_argument("--thresh", type=float, default=2.0, help="Threshold (px) for only_large")
    parser.add_argument("--channels", type=str, default=None, help="Comma-separated channel indices to print (e.g. '0,1,2')")
    args = parser.parse_args()

    only_channels = None
    if args.channels:
        only_channels = [int(x) for x in args.channels.split(',') if x.strip().isdigit()]

    print_frame_info(args.npz_file, frame_idx=args.frame, only_large=args.only_large, thresh=args.thresh, only_channels=only_channels)