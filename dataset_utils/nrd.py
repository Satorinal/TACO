import os
import numpy as np
import torch
import matplotlib
from PIL import Image
from scipy.ndimage import zoom

CMAP = 'viridis'

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def tensor_to_vis_heatmaps(tensor_path, out_dir, scale=8, cmap_name=CMAP, upsample_to_hr=True):
    """
    Load tensor (C,F,H_lr,W_lr) and save per-channel per-frame heatmap images.

    Args:
      tensor_path: path to {cam}_keypoint.tensors.pth
      out_dir: directory to save results; saved layout: out_dir/<cam_base>/per_channel/pt_{:02d}/frame_{:03d}.png
      scale: upscale factor from LR -> HR when upsample_to_hr True
      cmap_name: matplotlib colormap name
      upsample_to_hr: if True, upsample each LR heatmap by `scale` before saving
    """
    t = torch.load(tensor_path, map_location='cpu')
    if not isinstance(t, torch.Tensor):
        raise ValueError("Loaded object is not a torch.Tensor")
    arr = t.to(torch.float32).numpy().astype(np.float32)

    # handle possible extra leading dim (e.g., (1,C,F,H,W))
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 4:
        raise ValueError(f"Unexpected tensor shape {arr.shape}, expected (C,F,H,W)")

    C, F, H_lr, W_lr = arr.shape
    cam_base = os.path.splitext(os.path.basename(tensor_path))[0]
    base_out = os.path.join(out_dir, cam_base, 'per_channel')
    ensure_dir(base_out)

    cmap = matplotlib.cm.get_cmap(cmap_name)

    for ci in range(C):
        ch_dir = os.path.join(base_out, f"pt_{ci+1:02d}")
        ensure_dir(ch_dir)
        for fi in range(F):
            hm = arr[ci, fi]  # (H_lr, W_lr)

            # Map negatives to [0,1] if present:
            if hm.min() < 0:
                hm_vis = (hm - hm.min()) / (hm.max() - hm.min() + 1e-12)
            else:
                # if already non-negative, normalize for visualization by max
                if hm.max() > 0:
                    hm_vis = hm / (hm.max() + 1e-12)
                else:
                    hm_vis = hm.copy()

            if upsample_to_hr and scale > 1:
                # zoom expects shape (H,W), zoom factors (scale, scale)
                hm_hr = zoom(hm_vis, zoom=(scale, scale), order=1)  # bilinear
                vis_arr = hm_hr
            else:
                vis_arr = hm_vis

            # normalize vis_arr to 0..1 for colormap mapping
            vmin = float(np.nanmin(vis_arr))
            vmax = float(np.nanmax(vis_arr))
            if vmax - vmin > 0:
                normed = (vis_arr - vmin) / (vmax - vmin)
            else:
                normed = np.clip(vis_arr, 0.0, 1.0)

            colored = cmap(normed)[:, :, :3]  # H x W x 3, float 0..1
            colored_uint8 = (colored * 255).astype(np.uint8)
            im = Image.fromarray(colored_uint8)

            save_path = os.path.join(ch_dir, f"frame_{fi:03d}.png")
            im.save(save_path)
    return os.path.join(out_dir, cam_base, 'per_channel')


tensor_path = "/public/home/yuxi/P2/scripts/wan2.1_fun/samples/of4/00000001_orikp.tensors.pth"
out_dir = "./recovered_vis"
saved_folder = tensor_to_vis_heatmaps(tensor_path, out_dir, scale=8, cmap_name='viridis', upsample_to_hr=True)
print("Saved per-channel heatmaps under:", saved_folder)