import os
from os.path import join, isfile, isdir, dirname, abspath
import argparse
import numpy as np
import trimesh
import torch
import cv2
import imageio
import pickle
from tqdm import tqdm
from wrap import Pyt3DWrapper
from pytorch3d.renderer import PointLights
from hand_pose_loader import read_hand_shape, mano_params_to_hand_info
import json
import pickle
import open3d as o3d
with open("/public/home/yuxi/TACO/dataset_utils/out/(stir, spoon, bowl)/20231105_019/right_hand_3d_joints.pkl", 'rb') as f:
    data = pickle.load(f)
    
print("The hand data:", data['joints_3d'].shape, data['joints_3d'][0])


hand_pose_dir = "/public/home/yuxi/taco/Hand_Poses/(pour in some, teapot, kettle)/20231031_110"
    # 加载手部形状和姿态
right_hand_beta = pickle.load(open(join(hand_pose_dir, "right_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
left_hand_beta = pickle.load(open(join(hand_pose_dir, "left_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()

device = "cuda"
    # 获取手部关节位置（需要vertices和faces）
r_vs, right_hand_joints, r_fs = mano_params_to_hand_info(
        join(hand_pose_dir, "right_hand.pkl"), 
        mano_beta=right_hand_beta, 
        side="right", 
        max_cnt=None, 
        return_pose=False, 
        return_faces=True, 
        device=device
)
print(right_hand_joints[0])

l_vs, left_hand_joints, l_fs = mano_params_to_hand_info(
    join(hand_pose_dir, "left_hand.pkl"), 
    mano_beta=left_hand_beta, 
    side="left", 
    max_cnt=None, 
    return_pose=False, 
    return_faces=True, 
    device=device
)

#trimesh.Trimesh(vertices=r_vs[0].copy(), faces=r_fs.copy())
#trimesh.Trimesh(vertices=l_vs[0].copy(), faces=l_fs.copy())

print(left_hand_joints[0])
if isinstance(r_vs, np.ndarray):
    rv = torch.from_numpy(r_vs)  # shape (1, Vr, 3)
else:
    rv = r_vs
if isinstance(l_vs, np.ndarray):
    lv = torch.from_numpy(l_vs)
else:
    lv = l_vs

# 按顶点维度拼接（cat dim=1）
# 假设 rv, lv 的 batch dim 在第0位，且我们只关心第0个
verts_cat = torch.cat([rv, lv], dim=1)   # (B, Vr+Vl, 3)
mano_verts = verts_cat[0].detach().cpu().numpy()  # (Vr+Vl, 3)

# 处理 faces（确保 0-based、numpy int）
rf = np.asarray(r_fs).astype(np.int64)
lf = np.asarray(l_fs).astype(np.int64)

# 如果面索引是 1-based（来自 OBJ），转换为 0-based
if rf.min() >= 1:
    rf = rf - 1
if lf.min() >= 1:
    lf = lf - 1

# 偏移左/右的顺序必须与 verts 拼接顺序对应
# 我们是 [rv, lv] 所以要将 lv 的 faces 偏移 Vr
Vr = rv.shape[1]  # 顶点数（torch 张量）
lf_offset = lf + Vr

faces_cat = np.vstack([rf, lf_offset])

# 构造 trimesh 并导出
mesh = trimesh.Trimesh(vertices=mano_verts, faces=faces_cat, process=False)
mesh.export('/public/home/yuxi/FMHR/two_hands_combined.obj')
print("The keypoint params:", left_hand_joints[0])
print("The keypoint params:", right_hand_joints[0])
print(right_hand_joints[0].shape)
print(np.concatenate([left_hand_joints[0], right_hand_joints[0]]))
#right_hand_vertices, _, right_hand_model_faces = mano_params_to_hand_info(join(hand_pose_dir, "right_hand.pkl"), mano_beta=right_hand_beta, side="right", max_cnt=None, return_pose=False, return_faces=True, device=device)
#left_hand_vertices, _, left_hand_model_faces = mano_params_to_hand_info(join(hand_pose_dir, "left_hand.pkl"), mano_beta=left_hand_beta, side="left", max_cnt=None, return_pose=False, return_faces=True, device=device)

import numpy as np

def load_xyz_points_numpy(path, skip_rows=0, delimiter=None):
    """
    Load an XYZ-like file where each data line contains numeric columns, first three are X,Y,Z.
    - path: filename
    - skip_rows: number of header lines to skip
    - delimiter: None (whitespace) or specify e.g. ','

    Returns: numpy array shape (N, D) where D >= 3
    """
    data = np.loadtxt(path, delimiter=delimiter, skiprows=skip_rows)
    return data

# 用法
pts = load_xyz_points_numpy("/public/home/yuxi/FMHR/demo_out/keypoints3d/keypoints_3d_2.xyz")  # pts.shape -> (N, >=3)
xyz = pts[:, :3]  # X,Y,Z


print(xyz)
gt = np.concatenate([left_hand_joints[0], right_hand_joints[0]])
error = gt-xyz
for i in range(len(error)):
    print(f"第{i}个关节误差为:", error[i], gt[i], xyz[i])

np.savetxt('gt.xyz', gt, delimiter=' ', header='XYZ coordinates', comments='')