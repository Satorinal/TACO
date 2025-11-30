import torch
import torch.nn as nn
from pytorch3d.renderer.blending import BlendParams
from pytorch3d.renderer import (
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
)

class CoordinateShader(nn.Module):
    """
    自定义Shader：渲染每个像素对应的3D世界坐标
    """
    def __init__(self, device="cpu", blend_params=None):
        super().__init__()
        self.blend_params = blend_params if blend_params is not None else BlendParams()
        
    def forward(self, fragments, meshes, **kwargs):
        """
        Args:
            fragments: 光栅化输出的片段信息
            meshes: 渲染的mesh
        Returns:
            images: (N, H, W, 4) 前3个channel是XYZ坐标，第4个是alpha通道
        """
        # 获取每个像素的重心坐标
        bary_coords = fragments.bary_coords  # (N, H, W, K, 3)
        
        # 获取像素对应的面片索引
        pix_to_face = fragments.pix_to_face  # (N, H, W, K)
        
        # 获取mesh的顶点坐标（世界坐标系）
        verts = meshes.verts_packed()  # (V, 3)
        faces = meshes.faces_packed()  # (F, 3)
        
        # 获取每个面片的顶点索引
        faces_verts = verts[faces]  # (F, 3, 3)
        
        N, H, W, K = pix_to_face.shape
        
        # 初始化输出图像
        images = torch.zeros((N, H, W, 4), dtype=torch.float32, device=fragments.pix_to_face.device)
        
        # 对于每个像素，计算其3D坐标
        # 只考虑最近的面片 (K=0)
        mask = pix_to_face[..., 0] >= 0  # (N, H, W) 有效像素mask
        
        # 获取有效像素的索引
        batch_idx, height_idx, width_idx = torch.where(mask)
        
        # 获取有效像素对应的面片
        valid_faces = pix_to_face[batch_idx, height_idx, width_idx, 0]  # (M,)
        valid_bary = bary_coords[batch_idx, height_idx, width_idx, 0, :]  # (M, 3)
        
        # 获取面片的三个顶点坐标
        face_coords = faces_verts[valid_faces]  # (M, 3, 3)
        
        # 使用重心坐标插值得到3D坐标
        # coord = w0*v0 + w1*v1 + w2*v2
        pixel_coords = torch.einsum('nk,nkc->nc', valid_bary, face_coords)  # (M, 3)
        
        # 填充到输出图像
        images[batch_idx, height_idx, width_idx, :3] = pixel_coords
        images[batch_idx, height_idx, width_idx, 3] = 1.0  # alpha通道设为1表示有效
        
        return images

class CoordinateRendererWrapper:
    """
    用于渲染3D坐标的渲染器包装类
    """
    def __init__(self, image_size=(1200, 900),
                 faces_per_pixel=1,
                 device='cuda:0',
                 blur_radius=0,
                 max_faces_per_bin=50000):
        self.image_size = image_size
        self.faces_per_pixel = faces_per_pixel
        self.max_faces_per_bin = max_faces_per_bin
        self.blur_radius = blur_radius
        self.device = device
        self.renderer = self.setup_renderer()

    def setup_renderer(self):
        raster_settings = RasterizationSettings(
            image_size=self.image_size[::-1],
            blur_radius=self.blur_radius,
            faces_per_pixel=self.faces_per_pixel,
            clip_barycentric_coords=False,
            max_faces_per_bin=self.max_faces_per_bin
        )
        
        shader = CoordinateShader(device=self.device)
        
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(raster_settings=raster_settings),
            shader=shader
        )
        return renderer

    def render(self, meshes, cameras):
        """
        渲染mesh，返回3D坐标图
        """
        coord_images = self.renderer(meshes, cameras=cameras)
        return coord_images[0, ..., :3].cpu().detach().numpy(), coord_images[0, ..., 3].cpu().detach().numpy()