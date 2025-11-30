import numpy as np
import cv2
import json
import os
from os.path import join
from typing import Tuple, List, Optional
import pickle
import torch
from tqdm import tqdm
from hand_pose_loader import read_hand_shape, mano_params_to_hand_info

class MANOUVMapper:
    """Generate UV position maps for MANO hand vertices with GPU acceleration"""
    
    def __init__(self, obj_path: str, uv_height: int = 480, uv_width: int = 832, device="cuda:0"):
        """
        Args:
            obj_path: Path to MANO OBJ file with UV coordinates
            uv_height: Height of UV position map
            uv_width: Width of UV position map
            device: Device for computation ('cuda:0' or 'cpu')
        """
        self.uv_height = uv_height
        self.uv_width = uv_width
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Parse OBJ file
        vertices, uv_coords, faces = self._parse_obj(obj_path)
        print(f"Loaded OBJ: {len(vertices)} vertices, {len(uv_coords)} UV coords, {len(faces)} faces")
        
        # Convert to torch tensors and move to device
        self.uv_coords = torch.from_numpy(uv_coords).float().to(self.device)
        self.faces = torch.from_numpy(faces).long().to(self.device)  # (N_faces, 3, 2) - [v_idx, vt_idx]
        
        # Pre-compute pixel grid
        y_coords, x_coords = torch.meshgrid(
            torch.arange(uv_height, device=self.device),
            torch.arange(uv_width, device=self.device),
            indexing='ij'
        )
        self.pixel_centers = torch.stack([x_coords + 0.5, y_coords + 0.5], dim=-1)  # (H, W, 2)
        
    def _parse_obj(self, obj_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
                        indices = parts[i].split('/')
                        v_idx = int(indices[0]) - 1
                        vt_idx = int(indices[1]) - 1 if len(indices) > 1 and indices[1] else -1
                        face.append([v_idx, vt_idx])
                    if all(f[1] >= 0 for f in face):  # Only keep faces with valid UV coords
                        faces.append(face)
        
        return np.array(vertices), np.array(uv_coords), np.array(faces)
    
    def _compute_barycentric_batch(self, points, tri_a, tri_b, tri_c):
        """
        Compute barycentric coordinates for a batch of points
        points: (N, 2), tri_a/b/c: (2,)
        Returns: (N, 3) barycentric coordinates [u, v, w]
        """
        v0 = tri_b - tri_a  # (2,)
        v1 = tri_c - tri_a  # (2,)
        v2 = points - tri_a.unsqueeze(0)  # (N, 2)
        
        d00 = torch.sum(v0 * v0)
        d01 = torch.sum(v0 * v1)
        d11 = torch.sum(v1 * v1)
        d20 = torch.sum(v2 * v0.unsqueeze(0), dim=1)  # (N,)
        d21 = torch.sum(v2 * v1.unsqueeze(0), dim=1)  # (N,)
        
        denom = d00 * d11 - d01 * d01
        
        # Avoid division by zero
        valid = torch.abs(denom) > 1e-8
        
        v = torch.zeros_like(d20)
        w = torch.zeros_like(d20)
        
        v[valid] = (d11 * d20[valid] - d01 * d21[valid]) / denom
        w[valid] = (d00 * d21[valid] - d01 * d20[valid]) / denom
        u = 1.0 - v - w
        
        return torch.stack([u, v, w], dim=-1)  # (N, 3)
    
    def generate_uv_position_map_fast(self, vertices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fast GPU-accelerated UV position map generation
        
        Args:
            vertices: Hand vertices tensor, shape (778, 3), on device
            
        Returns:
            position_map: UV position map, shape (H, W, 3)
            mask: Valid pixel mask, shape (H, W)
        """
        position_map = torch.zeros(self.uv_height, self.uv_width, 3, device=self.device)
        mask = torch.zeros(self.uv_height, self.uv_width, device=self.device, dtype=torch.bool)
        
        # Process each face
        for face_idx in range(self.faces.shape[0]):
            face = self.faces[face_idx]  # (3, 2) - [[v0, vt0], [v1, vt1], [v2, vt2]]
            
            v_indices = face[:, 0]  # (3,)
            vt_indices = face[:, 1]  # (3,)
            
            # Get UV coordinates and 3D positions
            uv_tri = self.uv_coords[vt_indices]  # (3, 2)
            pos_tri = vertices[v_indices]  # (3, 3)
            
            # Convert UV to pixel coordinates
            uv_px = uv_tri.clone()
            uv_px[:, 0] = uv_px[:, 0] * self.uv_width
            uv_px[:, 1] = (1 - uv_px[:, 1]) * self.uv_height
            
            # Get bounding box
            min_x = max(0, int(torch.floor(uv_px[:, 0].min()).item()))
            max_x = min(self.uv_width - 1, int(torch.ceil(uv_px[:, 0].max()).item()))
            min_y = max(0, int(torch.floor(uv_px[:, 1].min()).item()))
            max_y = min(self.uv_height - 1, int(torch.ceil(uv_px[:, 1].max()).item()))
            
            if max_x < min_x or max_y < min_y:
                continue
            
            # Get pixel centers in bounding box
            bbox_pixels = self.pixel_centers[min_y:max_y+1, min_x:max_x+1]  # (h, w, 2)
            h, w = bbox_pixels.shape[:2]
            bbox_pixels_flat = bbox_pixels.reshape(-1, 2)  # (h*w, 2)
            
            # Compute barycentric coordinates
            bary = self._compute_barycentric_batch(bbox_pixels_flat, uv_px[0], uv_px[1], uv_px[2])  # (h*w, 3)
            
            # Check which pixels are inside triangle
            inside = (bary[:, 0] >= -1e-6) & (bary[:, 1] >= -1e-6) & (bary[:, 2] >= -1e-6)  # (h*w,)
            
            if inside.any():
                # Interpolate 3D positions
                bary_inside = bary[inside]  # (N_inside, 3)
                interpolated_pos = torch.sum(bary_inside.unsqueeze(-1) * pos_tri.unsqueeze(0), dim=1)  # (N_inside, 3)
                
                # Get pixel indices
                inside_indices = torch.nonzero(inside, as_tuple=False).squeeze(-1)
                y_indices = inside_indices // w + min_y
                x_indices = inside_indices % w + min_x
                
                # Fill position map
                position_map[y_indices, x_indices] = interpolated_pos
                mask[y_indices, x_indices] = True
        
        return position_map, mask
    
    def generate_batch_uv_position_maps(self, vertices_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate UV position maps for a batch of frames with GPU acceleration
        
        Args:
            vertices_batch: Batch of hand vertices, shape (N_frames, 778, 3), numpy array
            
        Returns:
            position_maps: UV position maps, shape (N_frames, H, W, 3), numpy array
            masks: Valid pixel masks, shape (N_frames, H, W), numpy array
        """
        n_frames = vertices_batch.shape[0]
        position_maps = np.zeros((n_frames, self.uv_height, self.uv_width, 3), dtype=np.float32)
        masks = np.zeros((n_frames, self.uv_height, self.uv_width), dtype=np.uint8)
        
        # Convert to torch tensor
        vertices_torch = torch.from_numpy(vertices_batch).float().to(self.device)
        
        # Process each frame
        for i in tqdm(range(n_frames), desc="    Generating UV maps", leave=False):
            pos_map, mask = self.generate_uv_position_map_fast(vertices_torch[i])
            position_maps[i] = pos_map.cpu().numpy()
            masks[i] = mask.cpu().numpy().astype(np.uint8)
        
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
            vis_image = (position_map * 255).clip(0, 255).astype(np.uint8)
        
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
                   mano_params_to_hand_info, metadata_path: str,
                   device="cuda:0"):
    """
    Process sequences listed in metadata.json to generate UV position maps for both hands.

    Args:
        dataset_root: Root directory containing Hand_Poses subdirectory
        out_dir: Output directory for UV maps and visualizations
        left_obj_path: Path to left hand MANO OBJ file with UV coordinates
        right_obj_path: Path to right hand MANO OBJ file with UV coordinates
        mano_params_to_hand_info: Function to extract hand vertices from poses
        metadata_path: Path to metadata.json (expects list of items with "path": ".../triplet/sequence/cam")
        device: Device for MANO processing
    """
    # Initialize UV mappers for both hands
    print("Initializing UV mappers...")
    print(f"  Left hand OBJ: {left_obj_path}")
    left_mapper = MANOUVMapper(left_obj_path, uv_height=480, uv_width=832, device=device)
    print(f"  Right hand OBJ: {right_obj_path}")
    right_mapper = MANOUVMapper(right_obj_path, uv_height=480, uv_width=832, device=device)

    # Load metadata
    print(f"Loading metadata from: {metadata_path}")
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    if not isinstance(metadata, list):
        raise ValueError("metadata.json must contain a list of items")

    # Keep last 10 items
    metadata_list = metadata[-80:]
    print(f"Using last {len(metadata_list)} entries from metadata")

    seen = set()  # track processed (triplet, sequence_name) to avoid duplicates

    # Process each metadata item
    for idx, item in enumerate(metadata_list):
        try:
            if isinstance(item, dict):
                rel_path = item.get("path") or item.get("rel_path") or item.get("relative_path")
            else:
                rel_path = None

            if not rel_path or not isinstance(rel_path, str):
                print(f"  [WARN] metadata item {idx} missing valid 'path', skipping.")
                continue

            # Normalize separators to '/'
            rel_path_norm = rel_path.replace('\\', '/')

            # Split into parts and take the first two components (triplet and sequence)
            parts = [p for p in rel_path_norm.split('/') if p != '']
            if len(parts) < 2:
                print(f"  [WARN] unexpected path format '{rel_path}', need at least 2 parts, skipping.")
                continue

            # If there are more than 2 parts (e.g. triplet/sequence/cam), drop everything after the first two
            triplet = parts[0]
            sequence_name = parts[1]

            # Skip if we've already processed this triplet/sequence (different camera only)
            key = (triplet, sequence_name)
            if key in seen:
                print(f"  [SKIP] Already processed {triplet}/{sequence_name} (different camera only), skipping.")
                continue
            seen.add(key)

            print(f"{'='*80}")
            print(f"[{idx+1}/{len(metadata_list)}] Processing {triplet}/{sequence_name} (from metadata path: {rel_path})")
            print(f"{'='*80}")

            # Input and output paths
            hand_pose_dir = join(dataset_root, "Hand_Poses", triplet, sequence_name)
            output_dir = join(out_dir, triplet, sequence_name)
            os.makedirs(output_dir, exist_ok=True)

            # Check expected files
            right_hand_shape_pkl = join(hand_pose_dir, "right_hand_shape.pkl")
            left_hand_shape_pkl = join(hand_pose_dir, "left_hand_shape.pkl")
            right_hand_pkl = join(hand_pose_dir, "right_hand.pkl")
            left_hand_pkl = join(hand_pose_dir, "left_hand.pkl")

            if not (os.path.exists(right_hand_shape_pkl) and os.path.exists(left_hand_shape_pkl)
                    and os.path.exists(right_hand_pkl) and os.path.exists(left_hand_pkl)):
                print(f"  [WARN] Missing expected files in {hand_pose_dir}, skipping.")
                continue

            # Load hand shape parameters
            print("  Loading hand shape parameters...")
            right_hand_beta = pickle.load(open(right_hand_shape_pkl, "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()
            left_hand_beta = pickle.load(open(left_hand_shape_pkl, "rb"))["hand_shape"].reshape(10).detach().cpu().numpy()

            # Extract hand vertices
            print("  Extracting right hand vertices...")
            right_hand_vertices, _, right_hand_model_faces = mano_params_to_hand_info(
                right_hand_pkl,
                mano_beta=right_hand_beta,
                side="right",
                max_cnt=None,
                return_pose=False,
                return_faces=True,
                device=device
            )

            print("  Extracting left hand vertices...")
            left_hand_vertices, _, left_hand_model_faces = mano_params_to_hand_info(
                left_hand_pkl,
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

            # Save right hand visualizations (first and last)
            if right_uv_maps.shape[0] > 0:
                vis_image = right_mapper.visualize_position_map(right_uv_maps[0], right_masks[0])
                vis_path = join(output_dir, f"right_uv_map_vis_frame_first.png")
                cv2.imwrite(vis_path, vis_image)
                vis_image = right_mapper.visualize_position_map(right_uv_maps[-1], right_masks[-1])
                vis_path = join(output_dir, f"right_uv_map_vis_frame_last.png")
                cv2.imwrite(vis_path, vis_image)
                print(f"  ✓ Saved right hand visualizations")
            else:
                print(f"  [WARN] No right frames to visualize.")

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
            print(f"  ✓ Saved left hand UV maps: {left_uv_map_path}, shape: {left_uv_maps.shape}")

            # Save left hand visualizations
            num_vis = min(5, left_uv_maps.shape[0])
            print(f"  Saving left hand visualizations for first {num_vis} frames...")
            for i in range(num_vis):
                vis_image = left_mapper.visualize_position_map(left_uv_maps[i], left_masks[i])
                vis_path = join(output_dir, f"left_uv_map_vis_frame_{i:03d}.png")
                cv2.imwrite(vis_path, vis_image)
            print(f"  ✓ Saved left hand visualizations")

            print(f"\n  ✅ Successfully completed {triplet}/{sequence_name}\n")

        except Exception as e:
            print(f"\n  ❌ Error processing item {idx} (path={item.get('path', None) if isinstance(item, dict) else None}): {e}")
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
    device = "cuda:0"
    metadata_path = "/public/home/yuxi/taco/metadata.json"
    
    # Import your MANO function
    # from your_module import mano_params_to_hand_info

    
    # Process dataset

    process_dataset(
        dataset_root=dataset_root,
        out_dir=out_dir,
        left_obj_path=left_obj_path,
        right_obj_path=right_obj_path,
        mano_params_to_hand_info=mano_params_to_hand_info,
        metadata_path=metadata_path,
        device=device
    )