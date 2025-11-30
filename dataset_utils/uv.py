import torch
import os
from os.path import join, isfile, isdir, dirname, abspath
from hand_pose_loader import read_hand_shape, mano_params_to_hand_info
import pickle
import numpy as np
import cv2
from typing import Tuple, List, Optional
import re


class MANOUVMapper:
    """Generate UV position maps for MANO hand vertices"""
    
    def __init__(self, obj_path: str, uv_height: int = 480, uv_width: int = 832):
        """
        Args:
            obj_path: Path to MANO OBJ file with UV coordinates
            uv_height: Height of UV position map
            uv_width: Width of UV position map
        """
        self.uv_height = uv_height
        self.uv_width = uv_width
        
        # Parse OBJ file
        self.vertices, self.uv_coords, self.faces = self._parse_obj(obj_path)
        print(f"Loaded OBJ: {len(self.vertices)} vertices, {len(self.uv_coords)} UV coords, {len(self.faces)} faces")
        
    def _parse_obj(self, obj_path: str) -> Tuple[np.ndarray, np.ndarray, List]:
        """Parse OBJ file to extract vertices, UV coordinates, and faces"""
        vertices = []
        uv_coords = []
        faces = []
        
        with open(obj_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                    
                parts = line.split()
                if not parts:
                    continue
                
                # Vertex positions (v x y z)
                if parts[0] == 'v':
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                
                # UV coordinates (vt u v)
                elif parts[0] == 'vt':
                    uv_coords.append([float(parts[1]), float(parts[2])])
                
                # Faces (f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3)
                elif parts[0] == 'f':
                    face = []
                    for i in range(1, 4):  # Process 3 vertices of triangle
                        # Parse v/vt/vn or v/vt or v format
                        indices = parts[i].split('/')
                        v_idx = int(indices[0]) - 1  # OBJ indices start from 1
                        vt_idx = int(indices[1]) - 1 if len(indices) > 1 and indices[1] else None
                        face.append((v_idx, vt_idx))
                    faces.append(face)
        
        return np.array(vertices), np.array(uv_coords), faces
    
    def _barycentric_coordinates(self, p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[float, float, float]:
        """
        Compute barycentric coordinates of point p with respect to triangle (a, b, c)
        Returns (u, v, w) where p = u*a + v*b + w*c and u+v+w=1
        """
        v0 = b - a
        v1 = c - a
        v2 = p - a
        
        d00 = np.dot(v0, v0)
        d01 = np.dot(v0, v1)
        d11 = np.dot(v1, v1)
        d20 = np.dot(v2, v0)
        d21 = np.dot(v2, v1)
        
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-8:
            return 0, 0, 0
        
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1.0 - v - w
        
        return u, v, w
    
    def _is_inside_triangle(self, u: float, v: float, w: float) -> bool:
        """Check if barycentric coordinates are inside triangle"""
        eps = -1e-6  # Small epsilon for numerical stability
        return u >= eps and v >= eps and w >= eps
    
    def _rasterize_triangle(self, uv_a: np.ndarray, uv_b: np.ndarray, uv_c: np.ndarray,
                           pos_a: np.ndarray, pos_b: np.ndarray, pos_c: np.ndarray,
                           position_map: np.ndarray, mask: np.ndarray):
        """
        Rasterize a triangle in UV space with barycentric interpolation
        
        Args:
            uv_a, uv_b, uv_c: UV coordinates of triangle vertices (normalized 0-1)
            pos_a, pos_b, pos_c: 3D positions of triangle vertices
            position_map: Output position map to fill
            mask: Output mask to mark filled pixels
        """
        # Convert UV coordinates to pixel coordinates
        uv_a_px = np.array([uv_a[0] * self.uv_width, (1 - uv_a[1]) * self.uv_height])
        uv_b_px = np.array([uv_b[0] * self.uv_width, (1 - uv_b[1]) * self.uv_height])
        uv_c_px = np.array([uv_c[0] * self.uv_width, (1 - uv_c[1]) * self.uv_height])
        
        # Get bounding box
        min_x = int(max(0, min(uv_a_px[0], uv_b_px[0], uv_c_px[0])))
        max_x = int(min(self.uv_width - 1, max(uv_a_px[0], uv_b_px[0], uv_c_px[0])))
        min_y = int(max(0, min(uv_a_px[1], uv_b_px[1], uv_c_px[1])))
        max_y = int(min(self.uv_height - 1, max(uv_a_px[1], uv_b_px[1], uv_c_px[1])))
        
        # Rasterize each pixel in bounding box
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                p = np.array([x + 0.5, y + 0.5])  # Pixel center
                
                # Compute barycentric coordinates
                u, v, w = self._barycentric_coordinates(p, uv_a_px, uv_b_px, uv_c_px)
                
                # Check if inside triangle
                if self._is_inside_triangle(u, v, w):
                    # Interpolate 3D position
                    interpolated_pos = u * pos_a + v * pos_b + w * pos_c
                    position_map[y, x] = interpolated_pos
                    mask[y, x] = 1
    
    def generate_uv_position_map(self, vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate UV position map for given hand vertices
        
        Args:
            vertices: Hand vertices array, shape (778, 3)
            
        Returns:
            position_map: UV position map, shape (H, W, 3), values are XYZ coordinates
            mask: Valid pixel mask, shape (H, W), 1 for valid pixels
        """
        assert vertices.shape == (778, 3), f"Expected vertices shape (778, 3), got {vertices.shape}"
        
        # Initialize position map and mask
        position_map = np.zeros((self.uv_height, self.uv_width, 3), dtype=np.float32)
        mask = np.zeros((self.uv_height, self.uv_width), dtype=np.uint8)
        
        # Rasterize each face
        for face in self.faces:
            # Extract vertex indices and UV indices
            v_indices = [face[i][0] for i in range(3)]
            vt_indices = [face[i][1] for i in range(3)]
            
            # Skip if any UV index is missing
            if None in vt_indices:
                continue
            
            # Get UV coordinates and 3D positions
            uv_coords_tri = [self.uv_coords[vt_indices[i]] for i in range(3)]
            positions_tri = [vertices[v_indices[i]] for i in range(3)]
            
            # Rasterize triangle
            self._rasterize_triangle(
                np.array(uv_coords_tri[0]), np.array(uv_coords_tri[1]), np.array(uv_coords_tri[2]),
                np.array(positions_tri[0]), np.array(positions_tri[1]), np.array(positions_tri[2]),
                position_map, mask
            )
        
        return position_map, mask
    
    def generate_batch_uv_position_maps(self, vertices_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate UV position maps for a batch of frames
        
        Args:
            vertices_batch: Batch of hand vertices, shape (N_frames, 778, 3)
            
        Returns:
            position_maps: UV position maps, shape (N_frames, H, W, 3)
            masks: Valid pixel masks, shape (N_frames, H, W)
        """
        n_frames = vertices_batch.shape[0]
        position_maps = np.zeros((n_frames, self.uv_height, self.uv_width, 3), dtype=np.float32)
        masks = np.zeros((n_frames, self.uv_height, self.uv_width), dtype=np.uint8)
        
        for i in range(n_frames):
            position_maps[i], masks[i] = self.generate_uv_position_map(vertices_batch[i])
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{n_frames} frames")
        
        return position_maps, masks
    
    def visualize_position_map(self, position_map: np.ndarray, mask: np.ndarray, 
                               normalize: bool = True) -> np.ndarray:
        """
        Visualize position map as RGB image
        
        Args:
            position_map: UV position map, shape (H, W, 3)
            mask: Valid pixel mask, shape (H, W)
            normalize: Whether to normalize positions to [0, 255] for visualization
            
        Returns:
            vis_image: RGB visualization, shape (H, W, 3), dtype uint8
        """
        if normalize:
            # Normalize valid positions to [0, 1] range
            valid_positions = position_map[mask > 0]
            if len(valid_positions) > 0:
                min_pos = valid_positions.min(axis=0)
                max_pos = valid_positions.max(axis=0)
                normalized_map = np.zeros_like(position_map)
                for c in range(3):
                    if max_pos[c] > min_pos[c]:
                        normalized_map[:, :, c] = (position_map[:, :, c] - min_pos[c]) / (max_pos[c] - min_pos[c])
                vis_image = (normalized_map * 255).astype(np.uint8)
            else:
                vis_image = np.zeros((self.uv_height, self.uv_width, 3), dtype=np.uint8)
        else:
            # Directly convert to uint8 (positions should be in appropriate range)
            vis_image = (position_map * 255).clip(0, 255).astype(np.uint8)
        
        # Set invalid pixels to black
        vis_image[mask == 0] = 0
        
        return vis_image


# Example usage
if __name__ == "__main__":
    # Example: Load OBJ and generate UV position maps
    obj_path = "/public/home/yuxi/taco/MANO_UV_left.obj"  # Replace with your OBJ file path
    
    # Initialize mapper
    mapper = MANOUVMapper(obj_path, uv_height=480, uv_width=832)
    
    # Example: Single frame
    # vertices = np.random.randn(778, 3) * 0.1  # Replace with actual MANO vertices
    # position_map, mask = mapper.generate_uv_position_map(vertices)
    # vis_image = mapper.visualize_position_map(position_map, mask)
    # cv2.imwrite("uv_position_map.png", vis_image)
    
    # Example: Batch processing
    # vertices_batch = np.random.randn(100, 778, 3) * 0.1  # Replace with actual MANO vertices
    # position_maps, masks = mapper.generate_batch_uv_position_maps(vertices_batch)
    # 
    # # Save first frame as example
    # vis_image = mapper.visualize_position_map(position_maps[0], masks[0])
    # cv2.imwrite("uv_position_map_frame0.png", vis_image)

    dataset_root = "/public/home/yuxi/taco"
    #object_model_root = args.object_model_root
    triplet = "(brush, brush, bowl)"
    sequence_name = "20230919_036"
    #save_path = args.save_path
    device = "cuda:0"
        
    #object_pose_dir = join(dataset_root, "Object_Poses", triplet, sequence_name)
    hand_pose_dir = join(dataset_root, "Hand_Poses", triplet, sequence_name)

    right_hand_beta = pickle.load(open(join(hand_pose_dir, "right_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
    left_hand_beta = pickle.load(open(join(hand_pose_dir, "left_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
    right_hand_vertices, _, right_hand_model_faces = mano_params_to_hand_info(join(hand_pose_dir, "right_hand.pkl"), mano_beta=right_hand_beta, side="right", max_cnt=None, return_pose=False, return_faces=True, device=device)
    left_hand_vertices, _, left_hand_model_faces = mano_params_to_hand_info(join(hand_pose_dir, "left_hand.pkl"), mano_beta=left_hand_beta, side="left", max_cnt=None, return_pose=False, return_faces=True, device=device)
    hand_vertices = left_hand_vertices
    vertices = hand_vertices[0]  # shape: (778, 3)
    position_map, mask = mapper.generate_uv_position_map(vertices)
    vis_image = mapper.visualize_position_map(position_map, mask)
    cv2.imwrite("output.png", vis_image)
    print("Done 1")
    # position_map: (480, 832, 3) - XYZ坐标
    # mask: (480, 832) - 1表示有效像素

    # 3. 批量处理（推荐）
    vertices_batch = hand_vertices  # shape: (N_frames, 778, 3)
    position_maps, masks = mapper.generate_batch_uv_position_maps(vertices_batch)
    # position_maps: (N_frames, 480, 832, 3)
    # masks: (N_frames, 480, 832)

    # 4. 可视化（可选）
    vis_image = mapper.visualize_position_map(position_map, mask)
    cv2.imwrite("output.png", vis_image)
