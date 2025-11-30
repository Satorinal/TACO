# 对角 bug！！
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
import torch
import pytorch3d
from pytorch3d.renderer import PerspectiveCameras


IMAGE_SIZE = (832, 480)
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
def compute_cropped_intrinsic(original_intrin, original_size=(1024,750), cropped_size=(832,480)):
    """
    根据中心裁剪前后的分辨率，计算新的内参矩阵。
    
    :param original_intrin: 原始内参矩阵，3x3 NumPy 数组
    :param original_size: 原始图像分辨率，tuple (width, height)
    :param cropped_size: 裁剪后图像分辨率，tuple (width, height)
    :return: 新内参矩阵，3x3 NumPy 数组
    """
    # 提取原始主点
    c_x = original_intrin[0, 2]
    c_y = original_intrin[1, 2]
    
    # 计算裁剪偏移量
    x_offset = (original_size[0] - cropped_size[0]) / 2
    y_offset = (original_size[1] - cropped_size[1]) / 2
    
    # 计算新主点
    c_x_new = c_x - x_offset
    c_y_new = c_y - y_offset
    
    # 构建新内参矩阵
    new_intrin = original_intrin.copy()
    new_intrin[0, 2] = c_x_new
    new_intrin[1, 2] = c_y_new
    
    return new_intrin


class PointProjector:
    def __init__(self, image_size, intrin, extrin, device='cuda:0'):
        """
        Initialize projector with image size and camera parameters.
        
        :param image_size: Tuple (width, height)
        :param intrin: 3x3 intrinsic matrix (numpy array)
        :param extrin: 4x4 extrinsic matrix (numpy array)
        :param device: Device for computation ('cuda:0' or 'cpu')
        """
        self.image_size = image_size
        self.device = device
        self.cameras = self.setup_camera(intrin, extrin)

    def setup_camera(self, intrin, extrin):
        """
        Set up PerspectiveCameras with intrinsic and extrinsic parameters.
        """
        # Extract focal length and principal point
        focal_length = torch.tensor((-intrin[0, 0], -intrin[1, 1]), dtype=torch.float32).unsqueeze(0).to(self.device)
        principal_point = torch.tensor((intrin[0, 2], intrin[1, 2]), dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Extract rotation and translation
        R = torch.from_numpy(extrin[:3, :3].T).unsqueeze(0).float().to(self.device)
        T = torch.from_numpy(extrin[:3, 3]).unsqueeze(0).float().to(self.device)
        
        # Check PyTorch3D version for compatibility
        pyt3d_version = pytorch3d.__version__
        if pyt3d_version >= '0.6.0':
            camera = PerspectiveCameras(
                focal_length=focal_length,
                principal_point=principal_point,
                image_size=((self.image_size[1], self.image_size[0]),),
                device=self.device,
                R=R,
                T=T,
                in_ndc=False
            )
        else:
            camera = PerspectiveCameras(
                focal_length=focal_length,
                principal_point=principal_point,
                image_size=((self.image_size[1], self.image_size[0]),),
                device=self.device,
                R=R,
                T=T
            )
        return camera


    def project_points(self, points_3d):
        """
        Project 3D points to 2D image coordinates.
        
        :param points_3d: Tensor of shape (N, 3) with 3D points in world coordinates
        :return: Numpy array of shape (N, 2) with 2D image coordinates (x, y)
        """
        # Ensure points are a tensor on the correct device
        if not torch.is_tensor(points_3d):
            points_3d = torch.tensor(points_3d, dtype=torch.float32).to(self.device)
        
        # Project points using the camera
        points_2d = self.cameras.transform_points(points_3d.unsqueeze(0))  # Add batch dimension
        points_2d  = self.cameras.transform_points_screen(points_3d.unsqueeze(0))
        points_2d = points_2d[0, :, :2]  # Remove batch dimension, keep (x, y)
        
        return points_2d.cpu().numpy()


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
    """可视化手部关节序列并保存2D投影坐标（跳过已存在的视频文件）"""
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
        
        #print("原来的K为")
        #print(INTRINSIC)
        #INTRINSIC = compute_cropped_intrinsic(INTRINSIC, original_size=(1024,750), cropped_size=(832,480))
        #print("现在的K为")
        #print(INTRINSIC)
        save_path = os.path.join(save_dir, f"{cam}.mp4")
        # 保存2D坐标的路径
        save_2d_path = os.path.join(save_dir, f"{cam}_2d_joints.pkl")

        # 如果视频已存在则跳过该 camera
        if os.path.exists(save_2d_path):
            print(f"Skipping camera {cam}: video already exists at {save_2d_path}")
            continue
        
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
        # 存储2D坐标的数组
        right_hand_2d_coords = []
        left_hand_2d_coords = []
        frame_indices = np.linspace(0, N - 1, 81, dtype=int)  # 生成均匀的帧索引
        for frame_idx in tqdm(frame_indices):
            # 获取当前帧的手部关节
            right_joints = right_hand_joints[frame_idx]
            left_joints = left_hand_joints[frame_idx]
            
            # 计算2D投影坐标
            #right_joints_2d = project_3d_to_2d(right_joints, INTRINSIC, EXTRINSIC)
            #left_joints_2d = project_3d_to_2d(left_joints, INTRINSIC, EXTRINSIC)
            #print("OLD Projected 2D points:\n", right_joints_2d)
            #print(right_joints.shape)

            projector = PointProjector(image_size=(1024, 750), intrin=INTRINSIC, extrin=EXTRINSIC, device='cpu')
    
            right_joints_2d = projector.project_points(right_joints)
            
            left_joints_2d = projector.project_points(left_joints)
            #print("右手的2D点为:")
            #print(right_joints_2d)
            #right_hand_2d_coords.append(right_joints_2d)
            #left_hand_2d_coords.append(left_joints_2d)

           

            def convert_from_bottom_right(pts, W=1024, H=750):
                """
                把以右下角为原点 (x 增大向左, y 增大向上) 的坐标转换为
                OpenCV 的左上角原点坐标 (x 增大向右, y 增大向下)。
                pts: (N,2) 数组或可转为数组的列表，格式为 [x, y]
                返回 (N,2) 的整数数组
                """
                pts = np.asarray(pts, dtype=float)
                # 处理 NaN 安全性
                mask_nan = np.isnan(pts).any(axis=1)
                # x' = W-1-x ; y' = H-1-y
                converted = np.empty_like(pts)
                converted[:, 0] = (W - 1) - pts[:, 0]
                converted[:, 1] = (H - 1) - pts[:, 1]
                # 保留 NaN
                converted[mask_nan] = np.nan
                return converted.astype(int)

            # 在绘图前调用
            #r_pts = convert_from_bottom_right(right_joints_2d)
            #l_pts = convert_from_bottom_right(left_joints_2d)
            r_pts = right_joints_2d
            l_pts = left_joints_2d

            def center_crop_points(pts, orig_w, orig_h, target_w, target_h, keep_outside=False):
                """
                把 pts（(N,2) 数组，格式为 [x,y]，以左上角为原点）以中心裁剪方式从原始尺寸(orig_w, orig_h)
                裁成目标尺寸(target_w, target_h)，并返回裁剪后坐标。
                
                参数：
                - pts: (N,2) 数组或可转为数组的数据结构（float），可能包含 np.nan 表示无效点
                - orig_w, orig_h: 原始画布宽、高（例如 1024, 750）
                - target_w, target_h: 目标裁剪宽、高（例如 832, 480）
                - keep_outside: 若 True，则仍返回平移后的点，即便它们落在裁剪框之外（外点不会被置为 NaN）。
                                若 False（默认），超出裁剪框的点会被置为 [np.nan, np.nan]
                
                返回：
                - cropped_pts: (N,2) numpy 数组，坐标以裁剪后图像左上角为 (0,0)；超出或原为 NaN 的点会是 NaN。
                """
                pts = np.asarray(pts, dtype=float)
                assert pts.ndim == 2 and pts.shape[1] == 2, "pts must be (N,2)"
                
                # 计算裁剪窗口左上角（取 floor 以保证窗口不越界；也可取 round）
                x0 = (orig_w - target_w) / 2.0
                y0 = (orig_h - target_h) / 2.0
                
                # 平移：把裁剪窗口左上角作为新的原点
                translated = pts.copy()
                translated[:, 0] = pts[:, 0] - x0
                translated[:, 1] = pts[:, 1] - y0
                
                # 若不保留裁剪外点，则把超出范围的点设为 NaN
                if not keep_outside:
                    invalid_mask = (
                        np.isnan(translated[:,0]) | np.isnan(translated[:,1]) |
                        (translated[:,0] < 0) | (translated[:,0] >= target_w) |
                        (translated[:,1] < 0) | (translated[:,1] >= target_h)
                    )
                    translated[invalid_mask] = np.nan
                
                return translated

            # 使用示例：
            orig_w, orig_h = 1024, 750
            target_w, target_h = 832, 480

            # 假设 r_pts, l_pts 是 (21,2) 数组（float 或 int）
            # r_pts = convert_from_bottom_right(right_joints_2d)  # 你已有的
            # l_pts = convert_from_bottom_right(left_joints_2d)

            r_pts = center_crop_points(r_pts, orig_w, orig_h, target_w, target_h, keep_outside=False)
            l_pts = center_crop_points(l_pts, orig_w, orig_h, target_w, target_h, keep_outside=False)

            H = 480
            W = 832
            canvas = np.ones((480, 832, 3), dtype=np.uint8) * 255  # 白色背景
            
            # 转为 numpy array，确保是整数坐标
            #r_pts = np.asarray(right_joints_2d).astype(int)
            #l_pts = np.asarray(left_joints_2d).astype(int)

            # 绘制红色实心圆点
            red = (0, 0, 255)  # BGR
            radius = 4         # 圆点半径，可调整
            thickness = -1     # 填充圆

            # 如果点可能在图外，先过滤
            def draw_points(pts):
                for (x, y) in pts:
                    if np.isnan(x) or np.isnan(y):
                        continue
                    x_i, y_i = int(x), int(y)
                    if 0 <= x_i < W and 0 <= y_i < H:
                        cv2.circle(canvas, (x_i, y_i), radius, red, thickness, lineType=cv2.LINE_AA)

            draw_points(r_pts)
            draw_points(l_pts)

            # 可选：保存每帧为图片
            out_path = f'frame_{frame_idx:04d}.png'
            draw_dir = os.path.join(save_dir, "draw")
            os.makedirs(draw_dir, exist_ok=True)
            if cam == "22070938" and frame_idx == 0:

                cv2.imwrite(os.path.join(draw_dir, f'{cam}_frame_{frame_idx:04d}.png'), canvas)

            right_hand_2d_coords.append(r_pts)
            left_hand_2d_coords.append(l_pts)


            
            # 创建手部骨骼mesh
            #right_skeleton_meshes = create_hand_skeleton_meshes(right_joints)
            #left_skeleton_meshes = create_hand_skeleton_meshes(left_joints)
            
            # 合并所有mesh
            #all_meshes = right_skeleton_meshes + left_skeleton_meshes

            # 渲染
            #render_result = pyt3d_wrapper.render_meshes(all_meshes)

            #img = (render_result[0] * 255).astype(np.uint8)
            #rgb_imgs.append(img)
        
        # 保存视频
        #imageio.mimsave(save_path, rgb_imgs, fps=30)
        
        # 保存2D坐标数据
        right_hand_2d_coords = np.array(right_hand_2d_coords)  # shape: (frames, 21, 2)
        left_hand_2d_coords = np.array(left_hand_2d_coords)    # shape: (frames, 21, 2)
        
        joints_2d_data = {
            'right_hand_2d': right_hand_2d_coords,
            'left_hand_2d': left_hand_2d_coords,
            'camera_id': cam,
            'intrinsic': INTRINSIC,
            'extrinsic': EXTRINSIC
        }
        
        with open(save_2d_path, 'wb') as f:
            pickle.dump(joints_2d_data, f)
        
        print(f"###### finish hand joint visualization Camera id: {cam}!!! ######")
        #print(f"Right hand 2D coordinates shape: {right_hand_2d_coords.shape}")
        #print(f"Left hand 2D coordinates shape: {left_hand_2d_coords.shape}")
        print(f"2D coordinates saved to: {save_2d_path}")

def visualize_hand_joints2(right_hand_joints, left_hand_joints, cams_json=None, save_dir=None, sampling_rate=2, device="cuda:0"):
    """可视化手部关节序列并保存2D投影坐标"""
    N = right_hand_joints.shape[0]
    assert left_hand_joints.shape[0] == N
    cams = ["22139946", "22139916", "22139913", "22139911", "22139910", "22139909", "22139905", "22070938"]
    
    with open(cams_json, 'r') as f:
        cam_poses = json.load(f)

    # 使用扩展颜色列表
    EXTENDED_COLOR_LIST = [
        [1.0, 0.0, 0.0],    # 红色 - 右手关节
        [0.0, 1.0, 0.0],    # 绿色 - 左手关节  
        [0.0, 0.0, 1.0],    # 蓝色 - 右手骨骼
        [1.0, 0.0, 1.0],    # 洋红色 - 左手骨骼
        [1.0, 1.0, 0.0],    # 黄色
        [0.0, 1.0, 1.0],    # 青色
        [1.0, 0.5, 0.0],    # 橙色
        [0.5, 0.0, 1.0],    # 紫色
        [0.0, 0.5, 1.0],    # 天蓝色
        [1.0, 0.0, 0.5],    # 粉红色
        [0.5, 1.0, 0.0],    # 浅绿色
        [1.0, 0.5, 0.5],    # 浅红色
        [0.5, 0.5, 1.0],    # 浅蓝色
        [0.5, 1.0, 0.5],    # 浅绿色
        [1.0, 1.0, 0.5],    # 浅黄色
        [0.5, 1.0, 1.0],    # 浅青色
        [1.0, 0.5, 1.0],    # 浅洋红色
        [0.7, 0.7, 0.7],    # 灰色
        [0.3, 0.3, 0.3],    # 深灰色
        [0.8, 0.8, 0.0],    # 橄榄色
        [0.0, 0.8, 0.8],    # 深青色
    ]

    for cam in cams:
        K, R, T = cam_poses[cam]["K"], cam_poses[cam]["R"], cam_poses[cam]["T"]
        K = np.array(K).reshape(3, 3) / 4.0
        w2c_mat = np.eye(4)
        w2c_mat[:3, :3] = np.array(R).reshape(3, 3)
        w2c_mat[:3, 3] = np.array(T)
        INTRINSIC = K
        EXTRINSIC = w2c_mat
        
        save_path = os.path.join(save_dir, f"{cam}.mp4")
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
        right_hand_2d_coords = []
        left_hand_2d_coords = []

        frame_indices = np.linspace(0, N - 1, 81, dtype=int)  # 生成均匀的帧索引
        for frame_idx in tqdm(frame_indices):
            right_joints = right_hand_joints[frame_idx]
            left_joints = left_hand_joints[frame_idx]

            right_joints_2d = project_3d_to_2d(right_joints, INTRINSIC, EXTRINSIC)
            left_joints_2d = project_3d_to_2d(left_joints, INTRINSIC, EXTRINSIC)
            print("OLD Projected 2D points:\n", right_joints_2d)

            projector = PointProjector(image_size=(1024, 750), intrin=INTRINSIC, extrin=EXTRINSIC, device='cpu')
    
            points_2d = projector.project_points(right_joints)
            print("New Projected 2D points:\n", points_2d)
            os.sys.exit()

            right_hand_2d_coords.append(right_joints_2d)
            left_hand_2d_coords.append(left_joints_2d)

            # 绘制每个关节的轨迹并保存为彩色视频
            frame_img = np.ones((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8) * 255  # 创建白色背景

            for joint_idx in range(21):  # 21个关节
                print(right_hand_2d_coords[frame_idx].shape)
                joint_2d = right_hand_2d_coords[frame_idx][joint_idx]  # 右手关节
                
                color = (int(EXTENDED_COLOR_LIST[joint_idx][0] * 255), 
                         int(EXTENDED_COLOR_LIST[joint_idx][1] * 255), 
                         int(EXTENDED_COLOR_LIST[joint_idx][2] * 255))
                cv2.circle(frame_img, tuple(joint_2d.astype(int)), 5, color, -1)

            rgb_imgs.append(frame_img)

        # 保存完整视频
        imageio.mimsave(save_path, rgb_imgs, fps=30)

        # 保存2D坐标数据
        right_hand_2d_coords = np.array(right_hand_2d_coords)
        left_hand_2d_coords = np.array(left_hand_2d_coords)

        joints_2d_data = {
            'right_hand_2d': right_hand_2d_coords,
            'left_hand_2d': left_hand_2d_coords,
            'camera_id': cam,
            'intrinsic': INTRINSIC,
            'extrinsic': EXTRINSIC,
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
    print(triplet)
    print(sequence_name)
    
    hand_pose_dir = join(dataset_root, "Hand_Poses", triplet, sequence_name)
    cam_pose_file = join(dataset_root, "Allocentric_Camera_Parameters", triplet, sequence_name, "calibration.json")
    output_dir = join(save_path, triplet, sequence_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载手部形状和姿态
    right_hand_beta = pickle.load(open(join(hand_pose_dir, "right_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
    left_hand_beta = pickle.load(open(join(hand_pose_dir, "left_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
    
    # 获取手部关节位置（不需要vertices和faces）
    _, right_hand_joints = mano_params_to_hand_info(
        join(hand_pose_dir, "right_hand.pkl"), 
        mano_beta=right_hand_beta, 
        side="right", 
        max_cnt=None, 
        return_pose=False, 
        return_faces=False, 
        device=device
    )
    
    _, left_hand_joints = mano_params_to_hand_info(
        join(hand_pose_dir, "left_hand.pkl"), 
        mano_beta=left_hand_beta, 
        side="left", 
        max_cnt=None, 
        return_pose=False, 
        return_faces=False, 
        device=device
    )
    
    # 可视化手部关节
    visualize_hand_joints(
        right_hand_joints, 
        left_hand_joints,
        cams_json=cam_pose_file,
        save_dir=output_dir, 
        sampling_rate=2,
        device=device
    )



def get_args():
    parser = argparse.ArgumentParser()
    ###################################################################
    parser.add_argument('--dataset_root', type=str, default="/public/home/yuxi/taco")
    parser.add_argument('--triplet', type=str, default="(pour in some, teapot, kettle)")
    parser.add_argument('--sequence_name', type=str, default="20231031_110")
    parser.add_argument('--save_path', type=str, default="./ts2d")
    parser.add_argument('--device', type=str, default="cuda:0")
    ###################################################################
    #(brush, roller, kettle)/20231103_113 (brush, brush, bowl)/20230919_036
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    process(args)


 