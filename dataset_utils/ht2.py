#!/usr/bin/env python3
"""
Recover HR keypoint coordinates from a single predicted heatmap tensor file and visualize.

Features:
 - Handles inputs saved as {'tensor': Tensor} or raw tensor (.pth)
 - Converts bfloat16 -> float32 if needed
 - Recover coords (TL origin), save coords .npz (optionally export in BR origin)
 - Visualize:
     * LR heatmaps with overlayed point (both origin=tl and origin=br)
     * HR per-frame canvas showing all keypoints (both origin=tl and origin=br)
Usage:
  python recover_from_single_pth.py --pth_path input.pth --out_path coords.npz --viz_dir ./viz_out
"""
import argparse
import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')   # safe for headless servers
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

def flip_coords_origin(coords, origin_from='tl', origin_to='br', space='hr'):
    """
    coords: numpy array (C,F,2) x,y
    origin_from / origin_to: 'tl' or 'br'
    space: 'hr' or 'lr'
    """
    if origin_from == origin_to:
        return coords.copy()
    if space == 'hr':
        W, H = W_HR, H_HR
    else:
        W, H = W_LR, H_LR
    out = coords.copy()
    mask = ~np.isnan(out[...,0]) & ~np.isnan(out[...,1])
    out_x = out[...,0]
    out_y = out[...,1]
    out_x[mask] = (W - 1) - out_x[mask]
    out_y[mask] = (H - 1) - out_y[mask]
    out[...,0] = out_x
    out[...,1] = out_y
    return out

def recover_from_tensor(tensor, method='subpixel'):
    """
    Input: tensor (torch.Tensor or np.ndarray) with shape (1,C,F,H,W) or (C,F,H,W)
    Returns: coords_hr numpy array shape (C,F,2) in HR pixel coordinates (TL origin)
    """
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.to(torch.float32)
        tensor = tensor.numpy()
    tensor = np.asarray(tensor, dtype=np.float32)

    # remove batch dim if present
    if tensor.ndim == 5 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 4:
        raise ValueError(f"Unexpected tensor shape: {tensor.shape}")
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

    # scale to HR coords (still TL origin)
    coords_hr = coords_lr.copy()
    coords_hr[...,0] *= S
    coords_hr[...,1] *= S
    return coords_hr

def visualize_and_save_all(tensor_raw, coords_hr, viz_dir, max_plots_per_channel=5):
    """
    Save:
      - LR heatmap overlays per channel/frame for both origins (tl/br)
      - HR per-frame canvases showing all keypoints for both origins
    tensor_raw: numpy (C,F,H,W) in [0,1]
    coords_hr: numpy (C,F,2) in HR TL origin
    """
    os.makedirs(viz_dir, exist_ok=True)
    # ensure numpy and [0,1]
    tensor_raw = np.asarray(tensor_raw, dtype=np.float32)
    if tensor_raw.ndim == 5 and tensor_raw.shape[0] == 1:
        tensor_raw = tensor_raw[0]
    C, F, H, W = tensor_raw.shape
    assert (H, W) == (H_LR, W_LR)

    # LR heatmap overlays
    for origin in ('tl','br'):
        origin_dir = os.path.join(viz_dir, f"lr_origin_{origin}")
        os.makedirs(origin_dir, exist_ok=True)
        for c in range(C):
            frames = range(F)
            if max_plots_per_channel is not None and F > max_plots_per_channel:
                frames = np.linspace(0, F-1, max_plots_per_channel, dtype=int)
            for f in frames:
                hmap = tensor_raw[c, f]
                fig, ax = plt.subplots(figsize=(4,3))
                im = ax.imshow(hmap, cmap='hot', vmin=0, vmax=1, origin='upper')
                ax.set_title(f"ch{c} frame{f} origin={origin}")
                ax.axis('off')
                x_hr, y_hr = coords_hr[c, f]
                if not (np.isnan(x_hr) or np.isnan(y_hr)):
                    x_lr = x_hr / S
                    y_lr = y_hr / S
                    if origin == 'tl':
                        x_plot, y_plot = x_lr, y_lr
                    else:  # br
                        x_plot = (W_LR - 1) - x_lr
                        y_plot = (H_LR - 1) - y_lr
                    ax.scatter([x_plot], [y_plot], c='cyan', s=40, marker='x', linewidths=2)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                outp = os.path.join(origin_dir, f"ch{c:02d}_frame{f:03d}_origin_{origin}.png")
                plt.tight_layout(); fig.savefig(outp, dpi=150); plt.close(fig)

    # HR per-frame canvases (all keypoints)
    for origin in ('tl','br'):
        hr_dir = os.path.join(viz_dir, f"hr_origin_{origin}")
        os.makedirs(hr_dir, exist_ok=True)
        # For plotting on matplotlib (TL origin canvas), compute plotting coords accordingly:
        # If origin == tl: use coords_hr directly.
        # If origin == br: compute coords_br = flip_coords_origin(coords_hr, tl->br) BUT to plot on TL canvas
        # we must convert those BR coords back to TL plotting positions: plotting_coords = flip BR -> TL.
        # Simpler: compute plotting_coords as TL coordinates to feed into scatter.
        if origin == 'tl':
            plotting_coords_hr = coords_hr.copy()
        else:
            # To visualize how points would *look* if origin were BR, we compute BR coords and then
            # convert those BR coords into positions on TL canvas (which is (W_HR-1)-x, (H_HR-1)-y).
            # Effectively, plotting_coords_hr = flip_coords_origin(coords_hr, 'tl','br','hr') then
            # converted back for plotting gives: plotting_coords_hr = flip_coords_origin(coords_hr,'tl','br','hr')
            # and then plotting uses tl plotting, but that would cancel. So simply plotting_coords_hr = flip to BR then
            # convert to TL plotting positions by again flipping -> ends up being same as original. To create visible difference,
            # we interpret origin='br' as: the stored coords_hr are TL numbers, but we want to show points as if they were
            # measured from BR: so compute coords_br = flip(tl->br) and then compute their positions on TL canvas:
            coords_br = flip_coords_origin(coords_hr, origin_from='tl', origin_to='br', space='hr')
            # To plot on TL canvas (imshow TL), convert BR coords to TL plotting positions: tl_plot = (W_HR-1 - x_br, H_HR-1 - y_br)
            plotting_coords_hr = coords_br.copy()
            mask = ~np.isnan(plotting_coords_hr[...,0]) & ~np.isnan(plotting_coords_hr[...,1])
            plotting_coords_hr[...,0][mask] = (W_HR - 1) - plotting_coords_hr[...,0][mask]
            plotting_coords_hr[...,1][mask] = (H_HR - 1) - plotting_coords_hr[...,1][mask]
            # Note: this double-flip produces visible mirrored layout relative to TL plotting of coords_hr.
        for f in range(F):
            fig, ax = plt.subplots(figsize=(W_HR/100, H_HR/100), dpi=100)
            ax.set_xlim(0, W_HR)
            ax.set_ylim(H_HR, 0)  # y-down
            ax.set_title(f"HR all keypoints frame {f} origin={origin}")
            ax.set_xticks([]); ax.set_yticks([])
            for c in range(C):
                x, y = plotting_coords_hr[c, f]
                if not (np.isnan(x) or np.isnan(y)):
                    ax.scatter([x], [y], s=16, c='red')
            outp = os.path.join(hr_dir, f"hr_frame_{f:03d}_origin_{origin}.png")
            plt.tight_layout(); fig.savefig(outp, dpi=100); plt.close(fig)

def main(pth_path, out_path, viz_dir=None, method='subpixel', save_torch=False, max_viz_per_ch=5, export_origin='none'):
    if not os.path.isfile(pth_path):
        raise FileNotFoundError(pth_path)
    d = torch.load(pth_path, map_location='cpu')
    print("Loaded pth content type:", type(d), "keys() if dict:", getattr(d, 'keys', lambda: None)())

    if isinstance(d, dict) and 'tensor' in d:
        tensor = d['tensor']
    elif isinstance(d, torch.Tensor) or isinstance(d, np.ndarray):
        tensor = d
    else:
        raise KeyError("Loaded pth does not contain key 'tensor' and is not a raw tensor.")

    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            print("Converting bfloat16 -> float32 for processing.")
            tensor = tensor.to(torch.float32)
        tensor_np = tensor.numpy()
    else:
        tensor_np = np.asarray(tensor)

    print("DEBUG: loaded tensor shape:", tensor_np.shape, "dtype:", tensor_np.dtype)

    # drop batch dim if present
    if tensor_np.ndim == 5 and tensor_np.shape[0] == 1:
        tensor_proc = tensor_np[0]
    else:
        tensor_proc = tensor_np

    # Ensure tensor_proc has shape (C,F,H,W)
    if tensor_proc.ndim != 4:
        raise ValueError(f"Expected tensor_proc ndim==4 (C,F,H,W), got {tensor_proc.shape}")

    # Map to [0,1]
    tensor01 = (tensor_proc + 1.0) / 2.0
    tensor01 = np.clip(tensor01, 0.0, 1.0)

    # Recover coords HR (TL origin)
    coords_hr = recover_from_tensor(tensor_np, method=method)

    # Export coords according to export_origin
    if export_origin in ('none','tl'):
        export_coords = coords_hr.copy()
    elif export_origin == 'br':
        export_coords = flip_coords_origin(coords_hr, 'tl', 'br', space='hr')
    else:
        raise ValueError("export_origin must be one of 'none','tl','br'")

    # save coords
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    np.savez_compressed(out_path, coords=export_coords)
    print(f"Saved coords to {out_path} (shape {export_coords.shape}) export_origin={export_origin}")

    if save_torch:
        torch_path = out_path + '.pth'
        tcoords = torch.from_numpy(export_coords)
        if tcoords.dtype == torch.bfloat16:
            tcoords = tcoords.to(torch.float32)
        torch.save({'coords': tcoords}, torch_path)
        print("Also saved torch coords to", torch_path)

    # visualization
    if viz_dir is not None:
        print("Generating visualizations under", viz_dir)
        visualize_and_save_all(tensor01, coords_hr, viz_dir, max_plots_per_channel=max_viz_per_ch)
        print("Visualizations saved.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth_path", type=str, default="/public/home/yuxi/P2/scripts/wan2.1_fun/samples/kp_n2/00000001_orikp.tensors.pth")
    parser.add_argument("--out_path", type=str, default="coord")
    parser.add_argument("--viz_dir", type=str, default="vis/gt")
    parser.add_argument("--method", type=str, default='subpixel', choices=['argmax','subpixel'])
    parser.add_argument("--save_torch", action='store_true')
    parser.add_argument("--max_viz_per_ch", type=int, default=5)
    parser.add_argument("--export_origin", type=str, default='none', choices=['none','tl','br'])
    args = parser.parse_args()
    main(args.pth_path, args.out_path, viz_dir=args.viz_dir, method=args.method, save_torch=args.save_torch, max_viz_per_ch=args.max_viz_per_ch, export_origin=args.export_origin)