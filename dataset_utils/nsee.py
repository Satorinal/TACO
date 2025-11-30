import torch
import numpy as np

def load_tensor(path):
    t = torch.load(path, map_location='cpu')
    if not isinstance(t, torch.Tensor):
        raise ValueError("Loaded object is not a torch.Tensor")
    return t.float()

def save_tensor(tensor, path):
    torch.save(tensor, path)

def stats(t):
    arr = t.cpu().numpy()
    # global mean over all elements
    return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max())

def transform_heatmaps(tensor, mode='per_map_max', out_range=(-1.0, 1.0), eps=1e-12):
    """
    tensor: torch.Tensor shape (C, F, H, W) or numpy array
    mode: 'global_minmax' | 'per_map_max' | 'per_map_sum_preserve'
      - 'global_minmax': min-max over entire tensor -> map to out_range
      - 'per_map_max': for each map (C,F) divide by its max (if max>0), then map [0,1]->out_range
      - 'per_map_sum_preserve': keep sum==1 for each map but linearly map value range so that sum preserved? (explained below)
    out_range: (low, high)
    eps: small value to avoid zero division
    Returns processed_tensor (torch.Tensor), info dict
    """
    assert mode in ('global_minmax', 'per_map_max', 'per_map_sum_preserve')

    # ensure float tensor
    t = tensor.clone().float()
    low, high = out_range

    orig_mean, orig_std, orig_min, orig_max = stats(t)

    if mode == 'global_minmax':
        tmin = float(t.min().item())
        tmax = float(t.max().item())
        if tmax - tmin < eps:
            t_out = torch.full_like(t, (low + high) / 2.0)
        else:
            t_out = (t - tmin) / (tmax - tmin)  # 0..1
            t_out = t_out * (high - low) + low
        mode_info = dict(mode=mode, tmin=tmin, tmax=tmax)

    elif mode == 'per_map_max':
        # process each (C,F) map
        C, F, H, W = t.shape
        t_out = torch.zeros_like(t)
        for c in range(C):
            for f in range(F):
                m = t[c, f]
                mmax = float(m.max().item())
                if mmax <= eps:
                    # leave zero map as low
                    t_out[c, f] = low
                else:
                    m_nn = m / (mmax + eps)  # 0..~1
                    t_out[c, f] = m_nn * (high - low) + low
        mode_info = dict(mode=mode)

    elif mode == 'per_map_sum_preserve':
        # keep each map sum==1 but shift/scale values to be centered in out_range while preserving sum.
        # One practical approach: first normalize to sum==1 (already true for your data), then scale all values by a factor s in (0,1]
        # and add a background offset b such that new values lie roughly in out_range. However adding positive b breaks sum==1.
        # Alternative: use affine mapping a * x where a in R to map values into out_range; but sum becomes a * 1 = a.
        # To keep sum==1, we can only apply permutation that preserves sum (e.g., multiply by 1). So 'sum_preserve' logical transforms are limited.
        # Here I implement: map each map x -> (x / xmax) to get peak=1, then map [0,1] -> out_range, but afterwards re-scale whole map so sum==1 again.
        # This preserves relative shape but forces sum back to 1. This effectively changes amplitude but keeps relative distribution.
        C, F, H, W = t.shape
        t_out = torch.zeros_like(t)
        for c in range(C):
            for f in range(F):
                m = t[c, f]
                mmax = float(m.max().item())
                if mmax <= eps:
                    t_out[c, f] = m  # all zero
                else:
                    m1 = m / (mmax + eps)  # 0..1
                    m1 = m1 * (high - low) + low  # mapped to out_range
                    # rescale to sum==1 if sum!=0
                    s = float(m1.sum().item())
                    if s > eps:
                        m1 = m1 / s
                    t_out[c, f] = m1
        mode_info = dict(mode=mode)

    new_mean, new_std, new_min, new_max = stats(t_out)
    info = dict(orig_mean=orig_mean, orig_std=orig_std, orig_min=orig_min, orig_max=orig_max,
                new_mean=new_mean, new_std=new_std, new_min=new_min, new_max=new_max,
                mode_info=mode_info)
    return t_out, info

# Example usage:
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default="/public/home/yuxi/TACO/dataset_utils/n2d/(pour in some, teapot, kettle)/20231031_110/22070938_keypoint.tensors.pth")
    parser.add_argument('--output', required=False, default=None, help="if set, save processed tensor here")
    parser.add_argument('--mode', choices=['global_minmax','per_map_max','per_map_sum_preserve'], default='per_map_max')
    parser.add_argument('--out_low', type=float, default=-1.0)
    parser.add_argument('--out_high', type=float, default=1.0)
    args = parser.parse_args()

    t = load_tensor(args.input)
    print("Original stats (mean,std,min,max):", stats(t))
    t2, info = transform_heatmaps(t, mode=args.mode, out_range=(args.out_low, args.out_high))
    print("Processed stats:", info)
    if args.output:
        save_tensor(t2, args.output)
        print("Saved processed tensor to", args.output)