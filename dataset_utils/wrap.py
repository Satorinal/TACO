"""
a simple wrapper for pytorch3d rendering - updated for hand joint visualization
"""

import numpy as np
import torch
import pytorch3d
import time
from copy import deepcopy
# Data structures and functions for rendering
from pytorch3d.renderer import (
    PointLights,
    AmbientLights,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    TexturesVertex,
    PerspectiveCameras,
    look_at_view_transform,
)
from pytorch3d.structures import Meshes, join_meshes_as_scene


# 扩展的颜色列表，支持更多mesh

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
    [0.0, 0.8, 0.8],    # 深青色 [0.8, 0.0, 0.8],    # 深紫色

]


class MeshRendererWrapper:
    "a simple wrapper for the pytorch3d mesh renderer"
    def __init__(self, image_size=(1200, 900),
                 faces_per_pixel=1,
                 device='cuda:0',
                 blur_radius=0, lights=None,
                 materials=None, max_faces_per_bin=50000):
        self.image_size = image_size
        self.faces_per_pixel=faces_per_pixel
        self.max_faces_per_bin=max_faces_per_bin # prevent overflow, see https://github.com/facebookresearch/pytorch3d/issues/348
        self.blur_radius = blur_radius
        self.device = device
        self.lights=lights if lights is not None else AmbientLights(
            ambient_color=((0.5, 0.5, 0.5),), device=device
        )
        self.materials = materials
        self.renderer = self.setup_renderer()

    def setup_renderer(self):
        # for sillhouette rendering
        sigma = 1e-4
        raster_settings = RasterizationSettings(
            image_size=self.image_size[::-1],  # input: (h, w)
            blur_radius=self.blur_radius,
            # blur_radius=np.log(1. / 1e-4 - 1.) * sigma, # this will create large sphere for each face
            faces_per_pixel=self.faces_per_pixel,
            clip_barycentric_coords=False,
            max_faces_per_bin=self.max_faces_per_bin
        )
        shader = SoftPhongShader(
            device=self.device,
            lights=self.lights,
            materials=self.materials)
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(
                raster_settings=raster_settings),
                shader=shader
        )
        return renderer

    def render(self, meshes, cameras, ret_mask=False):
        images = self.renderer(meshes, cameras=cameras)
        # print(images.shape)
        if ret_mask:
            mask = images[0, ..., 3].cpu().detach().numpy()
            return images[0, ..., :3].cpu().detach().numpy(), mask > 0
        return images[0, ..., :3].cpu().detach().numpy()


class Pyt3DWrapper:
    def __init__(self, image_size, device='cuda:0', colors=None, use_fixed_cameras=False, eyes=None, intrin=None, extrin=None, lights=None):
        self.renderer = MeshRendererWrapper(image_size, device=device, lights=lights)
        self.image_size = image_size
        self.use_fixed_cameras = use_fixed_cameras
        self.device = device
        if use_fixed_cameras:
            self.setup_intrin_extrin(intrin, extrin)
        elif not eyes is None:
            self.cameras = self.get_surround_cameras(eyes=eyes, n_poses=len(eyes), device=device)
        else:
            self.cameras = self.get_surround_cameras(device=device)
        # 使用扩展的颜色列表
        self.colors = deepcopy(colors) if colors is not None else deepcopy(EXTENDED_COLOR_LIST)
    
    def setup_intrin_extrin(self, intrin, extrin):
        focal_length = torch.tensor((-intrin[0, 0], -intrin[1, 1]), dtype=torch.float32).unsqueeze(0)
        cam_center = torch.tensor((intrin[0, 2], intrin[1, 2]), dtype=torch.float32).unsqueeze(0)
        R = torch.from_numpy(extrin[:3, :3].T).unsqueeze(0)
        T = torch.from_numpy(extrin[:3, 3]).unsqueeze(0)
        pyt3d_version = pytorch3d.__version__
        if pyt3d_version >= '0.6.0':
            self.cameras = [PerspectiveCameras(focal_length=focal_length, principal_point=cam_center, image_size=((self.image_size[1], self.image_size[0]),), device=self.device, R=R, T=T, in_ndc=False)]
        else:
            self.cameras = [PerspectiveCameras(focal_length=focal_length, principal_point=cam_center, image_size=((self.image_size[1], self.image_size[0]),), device=self.device, R=R, T=T)]
    
    @staticmethod
    def get_surround_cameras(radius=0.5, eyes=None, n_poses=30, up=(0.0, 0.0, 1.0), device='cuda:0'):
        fx, fy = 1000, 1000  # focal length
        cx, cy = 512, 512  # camera centers
        color_w, color_h = 1024, 1024  # mock
        cam_center = torch.tensor((cx, cy), dtype=torch.float32).unsqueeze(0)
        focal_length = torch.tensor((fx, fy), dtype=torch.float32).unsqueeze(0)

        cameras = []
        if eyes is None:
            eyes = []
            for theta in np.linspace(0, 2 * np.pi, n_poses + 1)[:-1]:
                if np.abs(up[1]) > 0:
                    eye = [np.cos(theta + np.pi / 2) * radius, 0.2, -np.sin(theta + np.pi / 2) * radius]
                else:
                    eye = [np.cos(theta + np.pi / 2) * radius, np.sin(theta + np.pi / 2) * radius, 0.2]
                print(eye)
                eyes.append(eye)
        
        for eye in eyes:
            R, T = look_at_view_transform(
                eye=(eye,),
                at=([0.0, 0.0, 0.0],),
                up=(up,),
            )
            pyt3d_version = pytorch3d.__version__
            if pyt3d_version >= '0.6.0':
                cam = PerspectiveCameras(focal_length=focal_length, principal_point=cam_center,
                                        image_size=((color_h, color_w),),
                                        device=device,
                                        R=R, T=T, in_ndc=False)
            else:
                cam = PerspectiveCameras(focal_length=focal_length, principal_point=cam_center,
                                        image_size=((color_h, color_w),),
                                        device=device,
                                        R=R, T=T)
            cameras.append(cam)
        return cameras

    def render_meshes(self, meshes, specified_vertices=None):
        """
        render a list of meshes
        :param meshes: a list of psbody meshes
        :return: rendered image
        """
        colors = deepcopy(self.colors)
        pyt3d_mesh = self.prepare_render(meshes, colors, specified_vertices)
        rends = []
        for cam in self.cameras:
            img = self.renderer.render(pyt3d_mesh, cam)
            rends.append(img)
        return rends

    def prepare_render(self, meshes, colors, specified_vertices, static_contact_color=[0.9, 0.2, 0.2]):
        py3d_meshes = []
        if specified_vertices is None:
            specified_vertices = [None] * len(meshes)
        
        # 确保颜色数量足够
        while len(colors) < len(meshes):
            colors.extend(deepcopy(EXTENDED_COLOR_LIST))
        
        for i, (mesh, sp_vs) in enumerate(zip(meshes, specified_vertices)):
            color = colors[i % len(colors)]
            vc = np.zeros_like(mesh.vertices)
            vc[:, :] = color
            if not sp_vs is None:  # render contact
                vc[sp_vs] = static_contact_color
            text = TexturesVertex([torch.from_numpy(vc).float().to(self.device)])
            py3d_mesh = Meshes([torch.from_numpy(mesh.vertices).float().to(self.device)], [torch.from_numpy(mesh.faces.astype(int)).long().to(self.device)],
                               text)
            py3d_meshes.append(py3d_mesh)
        joined = join_meshes_as_scene(py3d_meshes)
        return joined