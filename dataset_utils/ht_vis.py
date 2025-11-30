#!/usr/bin/env python3
"""
Recover HR keypoint coordinates from a single predicted heatmap tensor file and visualize.

Usage example:
  python recover_from_single_pth.py \
    --pth_path /path/to/pred.pth \
    --out_path ./rec_coords.npz \
    --viz_dir ./viz_out \
    --method subpixel \
    --save_torch

Outputs:
  - coords npz at --out_path (contains 'coords' : shape (C,F,2) HR pixels)
  - per-channel/frame visualization PNGs under --viz_dir (optional)
  - optional torch .pth with {'coords': tensor}
"""
import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

# constants (match your generation)
W_HR = 832
H_HR = 480
S = 8
W_LR = W_HR // S
H_LR = H_HR // S

def argmax_coords_from_map(hmap):
    idx = np.argmax(hmap)
    y, x = divmod(idx, hmap.shape[1])
    return float(x), float(y)

def subpixel_centroid(hmap, px, py, window=3):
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

def recover_from_tensor(tensor, method='subpixel'):
    """
    tensor: numpy array shape (C, F, H, W) or (1, C, F, H, W) or torch.Tensor
    returns coords_hr: numpy array (C, F, 2)  (x_hr, y_hr)
    """
    # if torch tensor, ensure on CPU and in supported dtype
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
        # convert unsupported bfloat16 -> float32
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.to(torch.float32)
        # convert to numpy
        tensor = tensor.numpy()

    tensor = np.asarray(tensor, dtype=np.float32)

    # remove batch dim if present
    if tensor.ndim == 5 and tensor.shape[0] == 1:
        tensor = tensor[0]  # now (C, F, H, W)
    if tensor.ndim != 4:
        raise ValueError(f"Unexpected tensor shape after batch removal: {tensor.shape}")

    C, F, H, W = tensor.shape
    if (H, W) != (H_LR, W_LR):
        raise ValueError(f"Unexpected LR spatial size: got (H,W)=({H},{W}), expected ({H_LR},{W_LR})")

    # map from [-1,1] -> [0,1]
    tensor01 = (tensor + 1.0) / 2.0
    tensor01 = np.clip(tensor01, 0.0, 1.0)

    coords_lr = np.full((C, F, 2), np.nan, dtype=np.float32)

    for c in range(C):
        for f in range(F):
            hmap = tensor01[c, f]
            if hmap.max() <= 0:
                continue
            x0, y0 = argmax_coords_from_map(hmap)
            if method == 'argmax':
                coords_lr[c, f, 0] = x0
                coords_lr[c, f, 1] = y0
            else:
                xr, yr = subpixel_centroid(hmap, x0, y0, window=3)
                coords_lr[c, f, 0] = xr
                coords_lr[c, f, 1] = yr

    # scale to HR
    coords_hr = coords_lr.copy()
    coords_hr[..., 0] = coords_hr[..., 0] * S
    coords_hr[..., 1] = coords_hr[..., 1] * S

    return coords_hr  # (C, F, 2)

def visualize_and_save(tensor_raw, coords_hr, viz_dir, method='subpixel', max_plots_per_channel=5):
    """
    tensor_raw: original tensor after mapping to [0,1] (numpy shape (C,F,H,W))
    coords_hr: numpy (C,F,2) HR coords (x,y)
    Saves per-channel/frame PNG visualizations to viz_dir.
    """
    os.makedirs(viz_dir, exist_ok=True)
    # ensure numpy and [0,1]
    if isinstance(tensor_raw, torch.Tensor):
        tensor_raw = tensor_raw.detach().cpu().numpy()
    tensor_raw = np.asarray(tensor_raw, dtype=np.float32)
    # remove batch dim if present
    if tensor_raw.ndim == 5 and tensor_raw.shape[0] == 1:
        tensor_raw = tensor_raw[0]
    C, F, H, W = tensor_raw.shape

    for c in range(C):
        # limit frames per channel to avoid too many images; you can remove this limit
        frames_to_plot = range(F)
        if max_plots_per_channel is not None and F > max_plots_per_channel:
            # pick evenly spaced frames
            frames_to_plot = np.linspace(0, F-1, max_plots_per_channel, dtype=int)
        for f in frames_to_plot:
            hmap = tensor_raw[c, f]
            # create figure
            fig, ax = plt.subplots(figsize=(4, 3))
            im = ax.imshow(hmap, cmap='hot', vmin=0, vmax=1, origin='upper')
            ax.set_title(f"Channel {c} Frame {f}")
            ax.axis('off')
            # overlay recovered point: convert HR->LR to overlay on this LR heatmap
            x_hr, y_hr = coords_hr[c, f]
            if not (np.isnan(x_hr) or np.isnan(y_hr)):
                x_lr = x_hr / S
                y_lr = y_hr / S
                # plot marker
                ax.scatter([x_lr], [y_lr], c='cyan', s=30, marker='x', linewidths=1.5)
            # colorbar small
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            out_fname = os.path.join(viz_dir, f"ch{c:02d}_frame{f:03d}.png")
            plt.tight_layout()
            fig.savefig(out_fname, dpi=150)
            plt.close(fig)

    # Additionally, create one HR canvas per frame plotting all keypoints (optional)
    hr_canvas_dir = os.path.join(viz_dir, "hr_frames")
    os.makedirs(hr_canvas_dir, exist_ok=True)
    for f in range(F):
        fig, ax = plt.subplots(figsize=(W_HR/100, H_HR/100), dpi=100)
        ax.set_xlim(0, W_HR)
        ax.set_ylim(H_HR, 0)  # y down
        ax.set_title(f"All keypoints frame {f} (HR coords)")
        ax.set_xticks([])
        ax.set_yticks([])
        # draw each keypoint as colored dot
        for c in range(C):
            x_hr, y_hr = coords_hr[c, f]
            print(x_hr, y_hr)
            if not (np.isnan(x_hr) or np.isnan(y_hr)):
                ax.scatter([x_hr], [y_hr], s=10, c='red')
        outf = os.path.join(hr_canvas_dir, f"hr_frame_{f:03d}.png")
        plt.tight_layout()
        fig.savefig(outf, dpi=100)
        plt.close(fig)

def main(pth_path, out_path, viz_dir=None, method='subpixel', save_torch=False, max_viz_per_ch=5):
    if not os.path.isfile(pth_path):
        raise FileNotFoundError(pth_path)
    d = torch.load(pth_path, map_location='cpu')
    print("Loaded pth content keys/type:", type(d), getattr(d, 'keys', lambda: None)())

    # Accept either {'tensor': tensor} or raw tensor saved directly
    if isinstance(d, dict) and 'tensor' in d:
        tensor = d['tensor']
    elif isinstance(d, torch.Tensor) or isinstance(d, np.ndarray):
        tensor = d
    else:
        raise KeyError("Loaded pth does not contain key 'tensor' and is not a raw tensor.")

    # ensure cpu and supported dtype
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            print("Converting bfloat16 -> float32 for saving/processing.")
            tensor = tensor.to(torch.float32)
        # convert to numpy for processing/visualization
        tensor_np = tensor.numpy()
    else:
        tensor_np = np.asarray(tensor)

    # If tensor has batch dim [1, C, F, H, W], drop it
    if tensor_np.ndim == 5 and tensor_np.shape[0] == 1:
        tensor_proc = tensor_np[0]
    else:
        tensor_proc = tensor_np

    # If input is (C,F,H,W) fine; if it's (1,C,F,H,W) handled above.
    # Map from [-1,1] to [0,1] for visualization/processing
    tensor01 = (tensor_proc + 1.0) / 2.0
    tensor01 = np.clip(tensor01, 0.0, 1.0)

    # recover coords
    coords_hr = recover_from_tensor(tensor_np, method=method)  # returns (C,F,2)

    # save coords npz
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    np.savez_compressed(out_path, coords=coords_hr)
    print(f"Saved coords to {out_path} with shape {coords_hr.shape} (C,F,2)")

    if save_torch:
        torch_path = out_path + '.pth'
        # ensure saved tensor dtype compatible (float32)
        tcoords = torch.from_numpy(coords_hr)
        if tcoords.dtype == torch.bfloat16:
            tcoords = tcoords.to(torch.float32)
        torch.save({'coords': tcoords}, torch_path)
        print(f"Also saved torch tensor to {torch_path}")

    # visualization
    if viz_dir is not None:
        print(f"Saving visualizations to {viz_dir} ...")
        visualize_and_save(tensor01, coords_hr, viz_dir, method=method, max_plots_per_channel=max_viz_per_ch)
        print("Visualizations saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth_path", type=str, default="/public/home/yuxi/P2/scripts/wan2.1_fun/samples/kp_n2/00000001_kp.tensors.pth", help="Input .pth file containing 'tensor' or raw tensor")
    parser.add_argument("--out_path", type=str, default="./coord", help="Output .npz path (will save 'coords')")
    parser.add_argument("--viz_dir", type=str, default="./vis/pd", help="Directory to save visualizations (PNG). If not given, no viz saved.")
    parser.add_argument("--method", type=str, default='subpixel', choices=['argmax', 'subpixel'])
    parser.add_argument("--save_torch", action='store_true', help="Also save torch .pth with {'coords': tensor}")
    parser.add_argument("--max_viz_per_ch", type=int, default=5, help="Max number of frames to visualize per channel (evenly sampled)")
    args = parser.parse_args()
    main(args.pth_path, args.out_path, viz_dir=args.viz_dir, method=args.method, save_torch=args.save_torch, max_viz_per_ch=args.max_viz_per_ch)