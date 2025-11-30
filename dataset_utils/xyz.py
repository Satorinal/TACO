import os
from os.path import join, isfile, isdir, dirname, abspath
import argparse
import numpy as np
import trimesh
import cv2
import imageio
import pickle
from tqdm import tqdm
from pyt3d_wrapper import Pyt3DWrapper
from pytorch3d.renderer import PointLights
from hand_pose_loader import read_hand_shape, mano_params_to_hand_info
import json
from coord_shader import CoordinateRendererWrapper
import numpy as np
import trimesh
import torch
from pytorch3d.structures import Meshes, join_meshes_as_scene
from tqdm import tqdm
import os
from os.path import dirname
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

class Pyt3DWrapper:
    """修改后的Wrapper，支持坐标渲染和颜色渲染两种模式"""
    
    def __init__(self, image_size, device='cuda:0', use_fixed_cameras=False, 
                 intrin=None, extrin=None, lights=None, render_mode='color'):
        """
        Args:
            render_mode: 'color' 或 'coordinate'
        """
        self.image_size = image_size
        self.use_fixed_cameras = use_fixed_cameras
        self.device = device
        self.render_mode = render_mode
        
        if render_mode == 'coordinate':
            self.renderer = CoordinateRendererWrapper(image_size, device=device)
        else:
            from pyt3d_wrapper import MeshRendererWrapper
            from pytorch3d.renderer import PointLights
            lights = lights if lights is not None else PointLights(device=device, location=[[0.0, 0.0, 2]])
            self.renderer = MeshRendererWrapper(image_size, device=device, lights=lights)
        
        if use_fixed_cameras:
            self.setup_intrin_extrin(intrin, extrin)
    
    def setup_intrin_extrin(self, intrin, extrin):
        import pytorch3d
        from pytorch3d.renderer import PerspectiveCameras
        
        focal_length = torch.tensor((-intrin[0, 0], -intrin[1, 1]), dtype=torch.float32).unsqueeze(0)
        cam_center = torch.tensor((intrin[0, 2], intrin[1, 2]), dtype=torch.float32).unsqueeze(0)
        R = torch.from_numpy(extrin[:3, :3].T).unsqueeze(0)
        T = torch.from_numpy(extrin[:3, 3]).unsqueeze(0)
        
        pyt3d_version = pytorch3d.__version__
        if pyt3d_version >= '0.6.0':
            self.cameras = [PerspectiveCameras(
                focal_length=focal_length, 
                principal_point=cam_center, 
                image_size=((self.image_size[1], self.image_size[0]),), 
                device=self.device, 
                R=R, T=T, 
                in_ndc=False
            )]
        else:
            self.cameras = [PerspectiveCameras(
                focal_length=focal_length, 
                principal_point=cam_center, 
                image_size=((self.image_size[1], self.image_size[0]),), 
                device=self.device, 
                R=R, T=T
            )]
    
    def render_meshes(self, meshes, render_hands_only=False):
        """
        渲染mesh列表
        Args:
            meshes: trimesh mesh列表
            render_hands_only: 如果为True，只渲染前两个mesh（双手）
        """
        if render_hands_only:
            meshes = meshes[:2]  # 只取双手
        
        # 转换为pytorch3d mesh
        py3d_meshes = []
        for mesh in meshes:
            py3d_mesh = Meshes(
                [torch.from_numpy(mesh.vertices).float().to(self.device)], 
                [torch.from_numpy(mesh.faces.astype(int)).long().to(self.device)]
            )
            py3d_meshes.append(py3d_mesh)
        
        joined = join_meshes_as_scene(py3d_meshes)
        
        rends = []
        for cam in self.cameras:
            if self.render_mode == 'coordinate':
                coord_img, mask = self.renderer.render(joined, cam)
                rends.append({'coords': coord_img, 'mask': mask})
            else:
                img = self.renderer.render(joined, cam)
                rends.append(img)
        
        return rends


def visualize_coordinates(tool_model, target_model, tool_poses, target_poses, 
                         right_hand_meshes, left_hand_meshes, 
                         INTRINSIC=None, EXTRINSIC=None, 
                         save_path=None, sampling_rate=1, device="cuda:0"):
    """
    渲染3D坐标并保存为.npy文件和.mp4视频
    """
    N = tool_poses.shape[0]
    
    if os.path.exists(save_path.replace('.mp4', '_coords.mp4')):
        print(f"文件已存在，跳过保存: {save_path.replace('.mp4', '_coords.mp4')}")
        return None, None

    tool_pts = tool_model.vertices
    tool_faces = tool_model.faces
    target_pts = target_model.vertices
    target_faces = target_model.faces
    
    # 使用坐标渲染模式
    pyt3d_wrapper = Pyt3DWrapper(
        image_size=IMAGE_SIZE, 
        use_fixed_cameras=True, 
        intrin=INTRINSIC, 
        extrin=EXTRINSIC, 
        device=device,
        render_mode='coordinate'
    )
    
    print("###### Start coordinate rendering ... ######")
    
    assert save_path is not None
    os.makedirs(dirname(save_path), exist_ok=True)
    
    coord_data = []
    mask_data = []
    rgb_imgs = []
    
    print(f"We have {N} frames in total but only use 81 frames")
    step = (N - 1) / (81 - 1)
    indices = [int(round(i * step)) for i in range(81)]
    print(f"Indices used till {indices[-1]}")
    
    # Compute bounding box for normalization
    all_coords = []
    for frame_idx in indices:
        right_hand_mesh = right_hand_meshes[frame_idx]
        left_hand_mesh = left_hand_meshes[frame_idx]
        meshes = [right_hand_mesh, left_hand_mesh]
        render_result = pyt3d_wrapper.render_meshes(meshes, render_hands_only=True)
        coord_img = render_result[0]['coords']  # (H, W, 3)
        mask = render_result[0]['mask']  # (H, W)
        valid_coords = coord_img[mask > 0]  # Extract valid coordinates
        all_coords.append(valid_coords)
    all_coords = np.concatenate(all_coords, axis=0)
    xyz_min = np.min(all_coords, axis=0)
    xyz_max = np.max(all_coords, axis=0)
    xyz_range = xyz_max - xyz_min
    xyz_range[xyz_range == 0] = 1.0  # Avoid division by zero
    
    for frame_idx in tqdm(indices):
        # 构造当前帧的mesh
        tool_pose = tool_poses[frame_idx]
        target_pose = target_poses[frame_idx]
        
        tool_mesh = trimesh.Trimesh(
            vertices=(tool_pts.copy() @ tool_pose[:3, :3].T) + tool_pose[:3, 3], 
            faces=tool_faces.copy()
        )
        target_mesh = trimesh.Trimesh(
            vertices=(target_pts.copy() @ target_pose[:3, :3].T) + target_pose[:3, 3], 
            faces=target_faces.copy()
        )
        right_hand_mesh = right_hand_meshes[frame_idx]
        left_hand_mesh = left_hand_meshes[frame_idx]
        
        meshes = [right_hand_mesh, left_hand_mesh, tool_mesh, target_mesh]
        
        # 渲染 - 只渲染双手的3D坐标
        render_result = pyt3d_wrapper.render_meshes(meshes, render_hands_only=True)
        
        coord_img = render_result[0]['coords']  # (H, W, 3) - XYZ坐标
        mask = render_result[0]['mask']  # (H, W) - 有效像素mask
        
        # Normalize XYZ coordinates to [0, 255] for visualization
        coord_normalized = (coord_img - xyz_min) / xyz_range  # Map to [0, 1]
        coord_normalized = np.clip(coord_normalized * 255.0, 0, 255).astype(np.uint8)
        # Apply mask: set invalid pixels to black
        coord_normalized[mask == 0] = [0, 0, 0]
        
        # Center crop
        height, width, _ = coord_img.shape
        t_h, t_w = 480, 832
        start_x = (width - t_w) // 2
        start_y = (height - t_h) // 2
        coord_img = coord_img[start_y:start_y + t_h, start_x:start_x + t_w]
        mask = mask[start_y:start_y + t_h, start_x:start_x + t_w]
        rgb_img = coord_normalized[start_y:start_y + t_h, start_x:start_x + t_w]
        
        coord_data.append(coord_img)
        mask_data.append(mask)
        rgb_imgs.append(rgb_img)
    
    # 保存为numpy数组
    coord_data = np.stack(coord_data, axis=0)  # (T, H, W, 3)
    rgb_data = np.stack(rgb_imgs, axis=0)
    mask_data = np.stack(mask_data, axis=0)  # (T, H, W)
    
    # 保存npy文件
    np.save(save_path.replace('.mp4', '_coords.npy'), coord_data)
    np.save(save_path.replace('.mp4', '_mask.npy'), mask_data)
    
    # 保存MP4视频
    video_path = save_path.replace('.mp4', '_coords.mp4')
    imageio.mimsave(video_path, rgb_imgs, fps=15)
    
    #print(f"Saved coordinate data: {coord_data.shape}")
    #print(f"Coordinate range - X: [{coord_data[..., 0].min():.3f}, {coord_data[..., 0].max():.3f}]")
    #print(f"Coordinate range - Y: [{coord_data[..., 1].min():.3f}, {coord_data[..., 1].max():.3f}]")
    #print(f"Coordinate range - Z: [{coord_data[..., 2].min():.3f}, {coord_data[..., 2].max():.3f}]")
    #print(f"RGB range - X: [{rgb_data[..., 0].min():.3f}, {rgb_data[..., 0].max():.3f}]")
    #print(f"RGB range - Y: [{rgb_data[..., 1].min():.3f}, {rgb_data[..., 1].max():.3f}]")
    #print(f"RGB range - Z: [{rgb_data[..., 2].min():.3f}, {rgb_data[..., 2].max():.3f}]")
    #print(f"Saved coordinate video: {video_path}")
    print("###### Finish coordinate rendering !!! ######")
    
    return coord_data, mask_data
    
def visualize(tool_model, target_model, tool_poses, target_poses, right_hand_meshes, left_hand_meshes, INTRINSIC=None, EXTRINSIC=None, save_path=None, sampling_rate=1, device="cuda:0"):
    N = tool_poses.shape[0]
    assert target_poses.shape[0] == N
    
    tool_pts = tool_model.vertices
    tool_faces = tool_model.faces
    target_pts = target_model.vertices
    target_faces = target_model.faces
    
    pyt3d_wrapper = Pyt3DWrapper(image_size=IMAGE_SIZE, use_fixed_cameras=True, intrin=INTRINSIC, extrin=EXTRINSIC, device=device, lights=PointLights(device=device, location=[[0.0, 0.0, 2]]))
    
    print("###### start visualization ... ######")
    
    assert not save_path is None
    os.makedirs(dirname(save_path), exist_ok=True)
    rgb_imgs = []
    print(f"We have {N} frames in total but only use 81 frames")
    step = (N - 1) / (81 - 1)  # 计算步长
    indices = [int(round(i * step)) for i in range(81)]  # 生成索引
    print(f"Indices used till {indices[-1]}")
    
    #for frame_idx in tqdm(range(0, N, sampling_rate)):
    for frame_idx in tqdm(indices):
        # get object poses in this frame
        tool_pose = tool_poses[frame_idx]
        target_pose = target_poses[frame_idx]
        
        # construct object meshes in this frame
        tool_mesh = trimesh.Trimesh(vertices=(tool_pts.copy() @ tool_pose[:3, :3].T) + tool_pose[:3, 3], faces=tool_faces.copy())
        target_mesh = trimesh.Trimesh(vertices=(target_pts.copy() @ target_pose[:3, :3].T) + target_pose[:3, 3], faces=target_faces.copy())
        right_hand_mesh = right_hand_meshes[frame_idx]
        left_hand_mesh = left_hand_meshes[frame_idx]
        meshes = [right_hand_mesh, left_hand_mesh, tool_mesh, target_mesh]
        #meshes = [right_hand_mesh, left_hand_mesh]
        
        # render
        render_result = pyt3d_wrapper.render_meshes(meshes)
        img = (render_result[0]*255).astype(np.uint8)

        height, width, _ = img.shape
        t_h = 480
        t_w = 832
        #print(f"We center crop from {img.shape} to {(t_h, t_w)}")
        start_x = (width - t_w) // 2
        start_y = (height - t_h) // 2
        img = img[start_y:start_y + t_h, start_x:start_x + t_w]
        rgb_imgs.append(img)
    
    # save
    #imageio.mimsave(save_path, rgb_imgs, duration=(1000/(30//sampling_rate)), loop=0)
    imageio.mimsave(save_path, rgb_imgs, fps=15)

    print("###### finish visualization !!! ######")


def process(args):
    dataset_root = args.dataset_root
    object_model_root = args.object_model_root
    triplet = args.triplet
    sequence_name = args.sequence_name
    save_path = args.save_path
    device = args.device
    
    object_pose_dir = join(dataset_root, "Object_Poses", triplet, sequence_name)
    hand_pose_dir = join(dataset_root, "Hand_Poses", triplet, sequence_name)
   
    cam_pose_file = join(dataset_root, "Allocentric_Camera_Parameters", triplet, sequence_name, "calibration.json")
    output_dir = join(save_path, triplet, sequence_name)
    os.makedirs(output_dir, exist_ok=True)
    cams = ["22139946", "22139916", "22139913", "22139911", "22139910", "22139909", "22139905", "22070938"]
    
    with open(cam_pose_file, 'r') as f:
        cam_poses = json.load(f)
    
    for cam in cams:
        print(f"###### Working on view {cam} ... ######")
        K, R, T = cam_poses[cam]["K"], cam_poses[cam]["R"], cam_poses[cam]["T"]
        K = np.array(K).reshape(3, 3) / 4.0
        w2c_mat = np.eye(4)
        w2c_mat[:3, :3] = np.array(R).reshape(3, 3)
        w2c_mat[:3, 3] = np.array(T)
        INTRINSIC = K
        EXTRINSIC = w2c_mat
        save_path = os.path.join(output_dir, f"{cam}.mp4")
        # get tool and target names
        tool_name, target_name = None, None
        for file_name in os.listdir(object_pose_dir):
            if file_name.startswith("tool_"):
                tool_name = file_name.split(".")[0].split("_")[-1]
            elif file_name.startswith("target_"):
                target_name = file_name.split(".")[0].split("_")[-1]
        assert (not tool_name is None) and (not target_name is None)
        
        # load object models and poses
        tool_model = trimesh.load(join(object_model_root, tool_name + "_cm.obj"))
        tool_model.vertices *= 0.01  # unit: m
        target_model = trimesh.load(join(object_model_root, target_name + "_cm.obj"))
        target_model.vertices *= 0.01  # unit: m
        tool_poses = np.load(join(object_pose_dir, "tool_" + tool_name + ".npy"))
        target_poses = np.load(join(object_pose_dir, "target_" + target_name + ".npy"))
        N_frame = tool_poses.shape[0]
        assert target_poses.shape[0] == N_frame
        
        # load hand shapes and poses
        right_hand_beta = pickle.load(open(join(hand_pose_dir, "right_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
        left_hand_beta = pickle.load(open(join(hand_pose_dir, "left_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
        right_hand_vertices, _, right_hand_model_faces = mano_params_to_hand_info(join(hand_pose_dir, "right_hand.pkl"), mano_beta=right_hand_beta, side="right", max_cnt=None, return_pose=False, return_faces=True, device=device)
        left_hand_vertices, _, left_hand_model_faces = mano_params_to_hand_info(join(hand_pose_dir, "left_hand.pkl"), mano_beta=left_hand_beta, side="left", max_cnt=None, return_pose=False, return_faces=True, device=device)
        assert right_hand_vertices.shape[0] == N_frame
        assert left_hand_vertices.shape[0] == N_frame
        right_hand_meshes = []
        left_hand_meshes = []
        for i in range(N_frame):
            right_hand_meshes.append(trimesh.Trimesh(vertices=right_hand_vertices[i].copy(), faces=right_hand_model_faces.copy()))
            left_hand_meshes.append(trimesh.Trimesh(vertices=left_hand_vertices[i].copy(), faces=left_hand_model_faces.copy()))
        
        # visualize object poses as an RGB video
        #visualize(tool_model, target_model, tool_poses, target_poses, right_hand_meshes, left_hand_meshes, INTRINSIC=INTRINSIC, EXTRINSIC=EXTRINSIC, save_path=save_path, sampling_rate=1, device=device)
        coord_data, mask_data = visualize_coordinates(
            tool_model, target_model, 
            tool_poses, target_poses, 
            right_hand_meshes, left_hand_meshes,
            INTRINSIC=INTRINSIC, 
            EXTRINSIC=EXTRINSIC,
            save_path=save_path,
            device=device
        )


def get_args():
    parser = argparse.ArgumentParser()
    ###################################################################
    parser.add_argument('--dataset_root', type=str, default="/public/home/yuxi/taco")
    parser.add_argument('--object_model_root', type=str, default="/public/home/yuxi/taco/object_models_released")
    parser.add_argument('--triplet', type=str, default="(skim off, bowl, bowl)")
    parser.add_argument('--sequence_name', type=str, default="20231013_142")
    parser.add_argument('--save_path', type=str, default="./ren/xyz")
    parser.add_argument('--device', type=str, default="cuda:0")
    ###################################################################

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    process(args)
