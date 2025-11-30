import os
from os.path import join, isfile, isdir, dirname, abspath
import argparse
import numpy as np
import trimesh
import cv2
import imageio
import pickle
from tqdm import tqdm
from wrap import Pyt3DWrapper
from pytorch3d.renderer import PointLights
from hand_pose_loader import read_hand_shape, mano_params_to_hand_info
import json

IMAGE_SIZE = (1024, 750)
INTRINSIC = np.float32([
    [9533.359863759411, 0.0, 2231.699969508665],
    [0.0, 9593.722282299485, 1699.3865932992662],
    [0.0,0.0,1.0]
]) / 4.0
CAMERA_TO_WORLD = np.float32([
    [-9.861640182402281463e-01, -6.260122508879048531e-02, 1.534979340110796397e-01, -2.296398434650619436e-01],
    [-1.649820266894134468e-01, 2.803133276113436434e-01, -9.456243277501432676e-01, 1.459474531833096833e+00],
    [1.616972472681078854e-02, -9.578650870455813759e-01, -2.867629945118802537e-01, 1.091449991261020935e+00],
    [0, 0, 0, 1],
])
EXTRINSIC = np.linalg.inv(CAMERA_TO_WORLD)
print("The fixed ex is:", EXTRINSIC)
R = [-0.9861640182402279, -0.16498202668941334, 0.016169724726810712, -0.06260122508879039, 0.28031332761134264, -0.9578650870455804, 0.1534979340110795, -0.9456243277501423, -0.2867629945118806]
T = [-0.003323930527926081, 0.621975942772883, 1.7283513324256168]
w2c_mat = np.eye(4)
w2c_mat[:3, :3] = np.array(R).reshape(3, 3)
w2c_mat[:3, 3] = np.array(T)
print("The W2C is:", w2c_mat)

# MANO手部关节连接定义
MANO_JOINT_CONNECTIONS = [
    # 拇指
    (0, 1), (1, 2), (2, 3), (3, 4),
    # 食指
    (0, 5), (5, 6), (6, 7), (7, 8),
    # 中指
    (0, 9), (9, 10), (10, 11), (11, 12),
    # 无名指
    (0, 13), (13, 14), (14, 15), (15, 16),
    # 小指
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def project_3d_to_2d(points_3d, intrinsic, extrinsic):
    """
    将3D点投影到2D图像平面
    Args:
        points_3d: (N, 3) 3D点坐标
        intrinsic: (3, 3) 相机内参矩阵
        extrinsic: (4, 4) 相机外参矩阵
    Returns:
        points_2d: (N, 2) 2D点坐标
    """
    # 转换为齐次坐标
    points_3d_homo = np.hstack([points_3d, np.ones((points_3d.shape[0], 1))])
    
    # 应用外参矩阵 (世界坐标系到相机坐标系)
    points_cam = (extrinsic @ points_3d_homo.T).T[:, :3]
    
    # 应用内参矩阵投影到2D
    points_2d_homo = (intrinsic @ points_cam.T).T
    
    # 转换为非齐次坐标
    points_2d = points_2d_homo[:, :2] / points_2d_homo[:, 2:3]
    
    return points_2d


def create_joint_sphere_mesh(joint_pos, radius=0.005):
    """创建关节点的球形mesh"""
    sphere = trimesh.creation.uv_sphere(radius=radius)
    sphere.vertices += joint_pos
    return sphere


def create_bone_cylinder_mesh(joint1_pos, joint2_pos, radius=0.002):
    """创建骨骼连接的圆柱形mesh"""
    direction = joint2_pos - joint1_pos
    length = np.linalg.norm(direction)
    
    if length < 1e-6:  # 避免长度为0的情况
        return None
    
    # 创建沿Z轴的圆柱
    cylinder = trimesh.creation.cylinder(radius=radius, height=length)
    
    # 计算旋转矩阵将圆柱对齐到骨骼方向
    z_axis = np.array([0, 0, 1])
    direction_normalized = direction / length
    
    # 如果方向向量与Z轴平行，不需要旋转
    if np.allclose(direction_normalized, z_axis):
        rotation_matrix = np.eye(3)
    elif np.allclose(direction_normalized, -z_axis):
        rotation_matrix = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    else:
        # 使用Rodrigues旋转公式
        v = np.cross(z_axis, direction_normalized)
        s = np.linalg.norm(v)
        c = np.dot(z_axis, direction_normalized)
        
        vx = np.array([[0, -v[2], v[1]],
                      [v[2], 0, -v[0]],
                      [-v[1], v[0], 0]])
        
        rotation_matrix = np.eye(3) + vx + np.dot(vx, vx) * ((1 - c) / (s ** 2))
    
    # 应用旋转和平移
    cylinder.vertices = cylinder.vertices @ rotation_matrix.T
    cylinder.vertices += (joint1_pos + joint2_pos) / 2
    
    return cylinder


def create_hand_skeleton_meshes(hand_joints, joint_radius=0.005, bone_radius=0.002):
    """根据手部关节创建骨骼mesh列表"""
    meshes = []
    
    # 创建关节点
    for joint_pos in hand_joints:
        joint_mesh = create_joint_sphere_mesh(joint_pos, joint_radius)
        meshes.append(joint_mesh)
    
    # 创建骨骼连接
    for joint1_idx, joint2_idx in MANO_JOINT_CONNECTIONS:
        bone_mesh = create_bone_cylinder_mesh(
            hand_joints[joint1_idx], 
            hand_joints[joint2_idx], 
            bone_radius
        )
        if bone_mesh is not None:
            meshes.append(bone_mesh)
    
    return meshes


def visualize_hand_joints(right_hand_joints, left_hand_joints, cams_json=None, save_dir=None, sampling_rate=2, device="cuda:0"):
    """可视化手部关节序列并保存2D投影坐标"""
    N = right_hand_joints.shape[0]
    assert left_hand_joints.shape[0] == N
    cams = ["22139946", "22139916", "22139913", "22139911", "22139910", "22139909", "22139905", "22070938"]
    
    with open(cams_json, 'r') as f:
        cam_poses = json.load(f)
    
    for cam in cams:
        K, R, T = cam_poses[cam]["K"], cam_poses[cam]["R"], cam_poses[cam]["T"]
        K = np.array(K).reshape(3, 3) / 4.0
        w2c_mat = np.eye(4)
        w2c_mat[:3, :3] = np.array(R).reshape(3, 3)
        w2c_mat[:3, 3] = np.array(T)
        INTRINSIC = K
        EXTRINSIC = w2c_mat
        
        save_path = os.path.join(save_dir, f"{cam}.mp4")
        # 新增：保存2D坐标的路径
        save_2d_path = os.path.join(save_dir, f"{cam}_2d_joints.pkl")
        
        pyt3d_wrapper = Pyt3DWrapper(
            image_size=IMAGE_SIZE, 
            use_fixed_cameras=True, 
            intrin=INTRINSIC, 
            extrin=EXTRINSIC, 
            device=device, 
            lights=PointLights(device=device, location=[[0.0, 0.0, 2]])
        )
        
        print(f"###### start hand joint visualization on Camera id: {cam}... ######")

        rgb_imgs = []
        # 新增：存储2D坐标的数组
        right_hand_2d_coords = []
        left_hand_2d_coords = []
        
        for frame_idx in tqdm(range(0, N, sampling_rate)):
            # 获取当前帧的手部关节
            right_joints = right_hand_joints[frame_idx]
            left_joints = left_hand_joints[frame_idx]
            
            # 新增：计算2D投影坐标
            right_joints_2d = project_3d_to_2d(right_joints, INTRINSIC, EXTRINSIC)
            left_joints_2d = project_3d_to_2d(left_joints, INTRINSIC, EXTRINSIC)
            
            right_hand_2d_coords.append(right_joints_2d)
            left_hand_2d_coords.append(left_joints_2d)
            
            # 创建手部骨骼mesh
            right_skeleton_meshes = create_hand_skeleton_meshes(right_joints)
            left_skeleton_meshes = create_hand_skeleton_meshes(left_joints)
            
            # 合并所有mesh
            all_meshes = right_skeleton_meshes + left_skeleton_meshes
            
            # 渲染
            render_result = pyt3d_wrapper.render_meshes(all_meshes)
            img = (render_result[0] * 255).astype(np.uint8)
            rgb_imgs.append(img)
        
        # 保存视频
        imageio.mimsave(save_path, rgb_imgs, fps=30)
        
        # 新增：保存2D坐标数据
        right_hand_2d_coords = np.array(right_hand_2d_coords)  # shape: (frames, 21, 2)
        left_hand_2d_coords = np.array(left_hand_2d_coords)    # shape: (frames, 21, 2)
        
        joints_2d_data = {
            'right_hand_2d': right_hand_2d_coords,
            'left_hand_2d': left_hand_2d_coords,
            'camera_id': cam,
            'intrinsic': INTRINSIC,
            'extrinsic': EXTRINSIC,
            'sampling_rate': sampling_rate
        }
        
        with open(save_2d_path, 'wb') as f:
            pickle.dump(joints_2d_data, f)
        
        print(f"###### finish hand joint visualization Camera id: {cam}!!! ######")
        print(f"Right hand 2D coordinates shape: {right_hand_2d_coords.shape}")
        print(f"Left hand 2D coordinates shape: {left_hand_2d_coords.shape}")
        print(f"2D coordinates saved to: {save_2d_path}")


def process(args):
    dataset_root = args.dataset_root
    triplet = args.triplet
    sequence_name = args.sequence_name
    save_path = args.save_path
    device = args.device
    
    hand_pose_dir = join(dataset_root, "Hand_Poses", triplet, sequence_name)
    cam_pose_file = join(dataset_root, "Allocentric_Camera_Parameters", triplet, sequence_name, "calibration.json")
    output_dir = join(save_path, triplet, sequence_name)
    os.makedirs(output_dir, exist_ok=True)
    with open(f"/public/home/yuxi/TACO/dataset_utils/out/{triplet}/{sequence_name}/right_hand_3d_joints.pkl", 'rb') as f:
        right_hand_joints = pickle.load(f)
    right_hand_joints = right_hand_joints['joints_3d']
    
    with open(f"/public/home/yuxi/TACO/dataset_utils/out/{triplet}/{sequence_name}/left_hand_3d_joints.pkl", 'rb') as f:
        left_hand_joints = pickle.load(f)
    left_hand_joints = left_hand_joints['joints_3d']
    
    
    # 可视化手部关节
    visualize_hand_joints(
        right_hand_joints, 
        left_hand_joints,
        cams_json=cam_pose_file,
        save_dir=output_dir, 
        sampling_rate=1,
        device=device
    )


def get_args():
    parser = argparse.ArgumentParser()
    ###################################################################
    parser.add_argument('--dataset_root', type=str, default="/public/home/yuxi/taco")
    parser.add_argument('--triplet', type=str, default="(stir, spoon, bowl)")
    parser.add_argument('--sequence_name', type=str, default="20231105_019")
    parser.add_argument('--save_path', type=str, default="./pred")
    parser.add_argument('--device', type=str, default="cuda:0")
    ###################################################################

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    process(args)