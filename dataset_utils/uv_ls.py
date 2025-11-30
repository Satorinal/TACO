import numpy as np
import cv2
import os
from typing import Tuple, List, Optional
import pickle
import torch
from os.path import join, isfile, isdir, dirname, abspath
from hand_pose_loader import read_hand_shape, mano_params_to_hand_info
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
            if (i + 1) % 20 == 0 or i == n_frames - 1:
                print(f"    Generated UV maps: {i + 1}/{n_frames} frames")
        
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


def list_triplet_sequence_combinations(base_path):
    """List all triplet and sequence combinations"""
    combinations = []
    
    for triplet in sorted(os.listdir(base_path)):
        triplet_path = os.path.join(base_path, triplet)
        if os.path.isdir(triplet_path):
            for sequence_name in sorted(os.listdir(triplet_path)):
                sequence_path = os.path.join(triplet_path, sequence_name)
                if os.path.isdir(sequence_path):
                    combinations.append((triplet, sequence_name))
    
    return combinations


def sample_81_frames(N):
    """Sample 81 frames evenly from N frames"""
    if N <= 81:
        return list(range(N))
    
    print(f"    We have {N} frames in total but only use 81 frames")
    step = (N - 1) / (81 - 1)
    indices = [int(round(i * step)) for i in range(81)]
    return indices


def process_dataset(dataset_root, out_dir, left_obj_path, right_obj_path, 
                   mano_params_to_hand_info, device="cuda:0"):
    """
    Process all sequences in the dataset to generate UV position maps for both hands
    
    Args:
        dataset_root: Root directory containing Hand_Poses subdirectory
        out_dir: Output directory for UV maps and visualizations
        left_obj_path: Path to left hand MANO OBJ file with UV coordinates
        right_obj_path: Path to right hand MANO OBJ file with UV coordinates
        mano_params_to_hand_info: Function to extract hand vertices from poses
        device: Device for MANO processing
    """
    # Initialize UV mappers for both hands
    print("Initializing UV mappers...")
    print(f"  Left hand OBJ: {left_obj_path}")
    left_mapper = MANOUVMapper(left_obj_path, uv_height=480, uv_width=832)
    print(f"  Right hand OBJ: {right_obj_path}")
    right_mapper = MANOUVMapper(right_obj_path, uv_height=480, uv_width=832)
    
    # Get all triplet-sequence combinations
    hand_pose_base = join(dataset_root, "Hand_Poses")
    combinations = list_triplet_sequence_combinations(hand_pose_base)
    combinations = combinations[-10:]
    print(f"\nFound {len(combinations)} triplet-sequence combinations\n")
    
    # Process each combination
    for idx, (triplet, sequence_name) in enumerate(combinations):
        print(f"{'='*80}")
        print(f"[{idx+1}/{len(combinations)}] Processing {triplet}/{sequence_name}")
        print(f"{'='*80}")
        
        # Input and output paths
        hand_pose_dir = join(dataset_root, "Hand_Poses", triplet, sequence_name)
        output_dir = join(out_dir, triplet, sequence_name)
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # Load hand shape parameters
            print("  Loading hand shape parameters...")
            right_hand_beta = pickle.load(open(join(hand_pose_dir, "right_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
            left_hand_beta = pickle.load(open(join(hand_pose_dir, "left_hand_shape.pkl"), "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
            
            # Extract hand vertices
            print("  Extracting right hand vertices...")
            right_hand_vertices, _, right_hand_model_faces = mano_params_to_hand_info(
                join(hand_pose_dir, "right_hand.pkl"), 
                mano_beta=right_hand_beta, 
                side="right", 
                max_cnt=None, 
                return_pose=False, 
                return_faces=True, 
                device=device
            )
            
            print("  Extracting left hand vertices...")
            left_hand_vertices, _, left_hand_model_faces = mano_params_to_hand_info(
                join(hand_pose_dir, "left_hand.pkl"), 
                mano_beta=left_hand_beta, 
                side="left", 
                max_cnt=None, 
                return_pose=False, 
                return_faces=True, 
                device=device
            )
            
            N_right = right_hand_vertices.shape[0]
            N_left = left_hand_vertices.shape[0]
            print(f"  Right hand: {N_right} frames, Left hand: {N_left} frames")
            
            # Process right hand
            print("\n  === Processing RIGHT hand ===")
            right_indices = sample_81_frames(N_right)
            right_sampled_vertices = right_hand_vertices[right_indices]
            print(f"  Selected {len(right_indices)} frames")
            
            print("  Generating right hand UV position maps...")
            right_uv_maps, right_masks = right_mapper.generate_batch_uv_position_maps(right_sampled_vertices)
            
            # Save right hand UV maps
            right_uv_map_path = join(output_dir, "right_uv_map.npy")
            np.save(right_uv_map_path, right_uv_maps)
            print(f"  ✓ Saved right hand UV maps: {right_uv_map_path}, shape: {right_uv_maps.shape}")
            
            # Save right hand visualizations
            num_vis = min(5, len(right_indices))
            print(f"  Saving right hand visualizations for first {num_vis} frames...")
            for i in range(num_vis):
                vis_image = right_mapper.visualize_position_map(right_uv_maps[i], right_masks[i])
                vis_path = join(output_dir, f"right_uv_map_vis_frame_{i:03d}.png")
                cv2.imwrite(vis_path, vis_image)
            print(f"  ✓ Saved right hand visualizations")
            
            # Process left hand
            print("\n  === Processing LEFT hand ===")
            left_indices = sample_81_frames(N_left)
            left_sampled_vertices = left_hand_vertices[left_indices]
            print(f"  Selected {len(left_indices)} frames")
            
            print("  Generating left hand UV position maps...")
            left_uv_maps, left_masks = left_mapper.generate_batch_uv_position_maps(left_sampled_vertices)
            
            # Save left hand UV maps
            left_uv_map_path = join(output_dir, "left_uv_map.npy")
            np.save(left_uv_map_path, left_uv_maps)
            print(f"  Saved left hand UV maps: {left_uv_map_path}, shape: {left_uv_maps.shape}")
            
            # Save left hand visualizations
            num_vis = min(5, len(left_indices))
            print(f"  Saving left hand visualizations for first {num_vis} frames...")
            for i in range(num_vis):
                vis_image = left_mapper.visualize_position_map(left_uv_maps[i], left_masks[i])
                vis_path = join(output_dir, f"left_uv_map_vis_frame_{i:03d}.png")
                cv2.imwrite(vis_path, vis_image)
            print(f"  Saved left hand visualizations")
            
            print(f"\n  Successfully completed {triplet}/{sequence_name}\n")
            
        except Exception as e:
            print(f"\n  Error processing {triplet}/{sequence_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*80)
    print("All sequences processed!")
    print("="*80)


# Main execution
if __name__ == "__main__":
    # Configuration
    dataset_root = "/public/home/yuxi/taco"        # Root directory containing Hand_Poses
    out_dir = "./uv_maps"         # Output directory for UV maps
    left_obj_path = "/public/home/yuxi/taco/MANO_UV_left.obj"   # Path to left hand MANO OBJ file
    right_obj_path = "/public/home/yuxi/taco/MANO_UV_right.obj" # Path to right hand MANO OBJ file
    device = "cuda:0"  # or "cpu"
    
    # Import your MANO function
    # from your_module import mano_params_to_hand_info
    
    # Example placeholder function (replace with your actual implementation)
    
    # Process dataset
    process_dataset(
        dataset_root=dataset_root,
        out_dir=out_dir,
        left_obj_path=left_obj_path,
        right_obj_path=right_obj_path,
        mano_params_to_hand_info=mano_params_to_hand_info,
        device=device
    )