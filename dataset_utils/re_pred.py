#!/usr/bin/env python3
"""
Recover HR keypoint coordinates from a single predicted heatmap tensor file.

Input .pth should contain {'tensor': Tensor} where tensor shape is either:
  - [1, C, F, H, W]  (batch dim present)
  - [C, F, H, W]     (no batch dim)

The script assumes the tensor values are in [-1, 1] (you said you used 2*x-1).
It will map back to [0,1] via (x + 1) / 2, then recover coordinates in LR pixels,
optionally apply subpixel centroid refinement, then scale by S to obtain HR coords.

Outputs a .npz file containing 'coords' : numpy array shape (C, F, 2) in HR pixels.
Optionally also saves a .pth with {'coords': torch.Tensor(...)}.

Usage:
  python recover_from_single_pth.py --pth_path /path/to/pred.pth --out_path ./rec_coords.npz --method subpixel
"""
import argparse
import os
import torch
import numpy as np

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
    tensor: numpy array shape (C, F, H, W) or (1, C, F, H, W)
    returns coords_hr: numpy array (C, F, 2)  (x_hr, y_hr)
    """
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu().numpy()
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
    # optional: clamp to [0,1] to avoid negative small values from numeric issues
    tensor01 = np.clip(tensor01, 0.0, 1.0)

    coords_lr = np.full((C, F, 2), np.nan, dtype=np.float32)

    for c in range(C):
        for f in range(F):
            hmap = tensor01[c, f]
            # if all zeros or negative, skip
            if hmap.max() <= 0:
                continue
            x0, y0 = argmax_coords_from_map(hmap)
            if method == 'argmax':
                coords_lr[c, f, 0] = x0
                coords_lr[c, f, 1] = y0
            elif method == 'subpixel':
                xr, yr = subpixel_centroid(hmap, x0, y0, window=3)
                coords_lr[c, f, 0] = xr
                coords_lr[c, f, 1] = yr
            else:
                raise ValueError("Unknown method: choose 'argmax' or 'subpixel'")

    # scale to HR
    coords_hr = coords_lr.copy()
    coords_hr[..., 0] = coords_hr[..., 0] * S
    coords_hr[..., 1] = coords_hr[..., 1] * S

    print(coords_hr[:, 0])
    return coords_hr  # (C, F, 2)

def main(pth_path, out_path, method='subpixel', save_torch=False):
    if not os.path.isfile(pth_path):
        raise FileNotFoundError(pth_path)
    d = torch.load(pth_path, map_location='cpu')
    print(d)

        # allow raw tensor file (saved directly)
    if isinstance(d, torch.Tensor) or isinstance(d, np.ndarray):
        tensor = d
        tensor = tensor.to(torch.float32)
    else:
        raise KeyError("Loaded pth does not contain key 'tensor' and is not a raw tensor.")
    
    coords_hr = recover_from_tensor(tensor, method=method)  # (C, F, 2)

    # save numpy .npz
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    np.savez_compressed(out_path, coords=coords_hr)
    print(f"Saved coords to {out_path} with shape {coords_hr.shape} (C,F,2)")

    if save_torch:
        torch_path = out_path + '.pth'
        torch.save({'coords': torch.from_numpy(coords_hr)}, torch_path)
        print(f"Also saved torch tensor to {torch_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth_path", type=str, default="/public/home/yuxi/P2/scripts/wan2.1_fun/samples/kp_n3/00000019_kp.tensors.pth", help="Input .pth file containing 'tensor'")
    parser.add_argument("--out_path", type=str, default="./coord", help="Output .npz path (will save 'coords')")
    parser.add_argument("--method", type=str, default='subpixel', choices=['argmax', 'subpixel'])
    parser.add_argument("--save_torch", action='store_true', help="Also save torch .pth with {'coords': tensor}")
    args = parser.parse_args()
    main(args.pth_path, args.out_path, method=args.method, save_torch=args.save_torch)