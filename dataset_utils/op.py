import os
import pickle
import numpy as np
from scipy.optimize import least_squares
import argparse
def load_camera_data(root, cam_id):
    """
    Load camera parameters and 2D joint coordinates from a .pkl file.
    Args:
        root (str): Root directory containing .pkl files.
        cam_id (str): Camera ID (filename without extension).
    Returns:
        dict: Contains intrinsics, extrinsics, and 2D joint coordinates.
    """
    pkl_path = os.path.join(root, f"{cam_id}_2d_joints.pkl")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data

def project_point(P, K, R, t):
    """
    Project a 3D point to 2D using camera parameters.
    Args:
        P (np.ndarray): 3D point (3,)
        K (np.ndarray): Intrinsic matrix (3x3)
        R (np.ndarray): Rotation matrix (3x3)
        t (np.ndarray): Translation vector (3,)
    Returns:
        np.ndarray: 2D point (2,)
    """
    P = np.array(P).reshape(3, 1)
    t = np.array(t).reshape(3, 1)
    P_cam = R @ P + t  # Transform to camera coordinates
    p_hom = K @ P_cam  # Project to image plane
    p_2d = p_hom[:2] / p_hom[2]  # Normalize to get pixel coordinates
    return p_2d.flatten()

def reprojection_error(P, K_list, R_list, t_list, points_2d, valid_mask):
    """
    Compute reprojection error for a 3D point across all cameras.
    Args:
        P (np.ndarray): 3D point (3,)
        K_list (list): List of intrinsic matrices for each camera
        R_list (list): List of rotation matrices for each camera
        t_list (list): List of translation vectors for each camera
        points_2d (np.ndarray): 2D points for all cameras (n_cams, 2)
        valid_mask (np.ndarray): Binary mask indicating valid 2D points (n_cams,)
    Returns:
        np.ndarray: Residuals (flattened reprojection errors)
    """
    residuals = []
    for i, (K, R, t, p_2d) in enumerate(zip(K_list, R_list, t_list, points_2d)):
        if valid_mask[i]:  # Only compute error for valid points
            p_proj = project_point(P, K, R, t)
            residuals.append(p_proj - p_2d)
    return np.concatenate(residuals)

def triangulate_joint(points_2d, K_list, R_list, t_list, valid_mask, init_guess=None):
    """
    Triangulate a single joint's 3D coordinates.
    Args:
        points_2d (np.ndarray): 2D points for all cameras (n_cams, 2)
        K_list (list): Intrinsic matrices
        R_list (list): Rotation matrices
        t_list (list): Translation vectors
        valid_mask (np.ndarray): Binary mask for valide points
        init_guess (np.ndarray): Initial guess for 3D point (optional)
    Returns:
        np.ndarray: Optimized 3D point (3,)
    """
    if init_guess is None:
        init_guess = np.zeros(3)  # Initialize at origin
    result = least_squares(
        fun=reprojection_error,
        x0=init_guess,
        args=(K_list, R_list, t_list, points_2d, valid_mask),
        method='trf',  # Trust Region Reflective algorithm
        loss='soft_l1'  # Robust to outliers
    )
    return result.x

def triangulate_hand_joints(root, cam_ids, hand_type='right'):
    """
    Reconstruct 3D hand joints from 8 camera views.
    Args:
        root (str): Directory containing .pkl files.
        cam_ids (list): List of 8 camera IDs.
        hand_type (str): 'right' or 'left' to specify hand.
    Returns:
        np.ndarray: 3D joint coordinates (n_frames, 21, 3)
    """
    # Load data from all cameras
    cam_data = [load_camera_data(root, cam_id) for cam_id in cam_ids]
    
    # Extract 2D joint data and camera parameters
    n_frames = cam_data[0][f'{hand_type}_hand_2d'].shape[0]
    n_joints = 21
    joints_2d_all = [data[f'{hand_type}_hand_2d'] for data in cam_data]  # (n_frames, 21, 2)
    K_list = [data['intrinsic'] for data in cam_data]  # (3, 3)
    extrinsics_list = [data['extrinsic'] for data in cam_data]
    
    # Handle extrinsics: assume either 4x4 matrix or separate R, t
    R_list = []
    t_list = []
    for ext in extrinsics_list:
        if ext.shape == (4, 4):
            R = ext[:3, :3]
            t = ext[:3, 3]
        else:  # Assume dict with 'R' and 't'
            R = ext['R']
            t = ext['t']
        R_list.append(R)
        t_list.append(t)
    
    # Initialize output
    joints_3d = np.zeros((n_frames, n_joints, 3))
    
    # Process each frame
    for frame in range(n_frames):
        print(f"Processing frame {frame + 1}/{n_frames}")
        # Process each joint
        for joint in range(n_joints):
            # Collect 2D points for this joint across all cameras
            points_2d = np.array([joints_2d[frame, joint] for joints_2d in joints_2d_all])  # (n_cams, 2)
            
            # Create validity mask (e.g., check if points are within image bounds or non-NaN)
            valid_mask = np.ones(len(cam_ids), dtype=bool)
            for i, p in enumerate(points_2d):
                if np.any(np.isnan(p)) or np.any(p < 0):  # Simple validity check
                    valid_mask[i] = False
            
            if np.sum(valid_mask) < 2:
                print(f"Warning: Joint {joint} in frame {frame} has fewer than 2 valid views.")
                joints_3d[frame, joint] = np.nan  # Mark as invalid
                continue
            
            # Triangulate the joint
            P_3d = triangulate_joint(points_2d, K_list, R_list, t_list, valid_mask)
            joints_3d[frame, joint] = P_3d
    
    return joints_3d

def save_results(joints_3d, output_path):
    """
    Save 3D joint coordinates to a .pkl file.
    Args:
        joints_3d (np.ndarray): 3D joints (n_frames, 21, 3)
        output_path (str): Path to save the results
    """
    with open(output_path, 'wb') as f:
        pickle.dump({'joints_3d': joints_3d}, f)
def get_args():
    parser = argparse.ArgumentParser()
    ###################################################################
    parser.add_argument('--dataset_root', type=str, default="/public/home/yuxi/TACO/dataset_utils/out")
    parser.add_argument('--triplet', type=str, default="(brush, brush, bowl)")
    parser.add_argument('--sequence_name', type=str, default="20230919_036")
    parser.add_argument('--save_path', type=str, default="./out")
    parser.add_argument('--device', type=str, default="cuda:0")
    ###################################################################
    #(brush, roller, kettle)/20231103_113 (brush, brush, bowl)/20230919_036
    args = parser.parse_args()
    return args
# Example usage
if __name__ == "__main__":
    args = get_args()
    root = f"/public/home/yuxi/TACO/dataset_utils/out/{args.triplet}/{args.sequence_name}"  # Replace with actual path
    cam_ids =  ["22139946", "22139916", "22139913", "22139911", "22139910", "22139909", "22139905", "22070938"]  # Replace with actual camera IDs
    hand_type = "left"  # or "left"
    
    # Reconstruct 3D joints
    joints_3d = triangulate_hand_joints(root, cam_ids, hand_type)
    
    # Save results
    output_path = os.path.join(root, f"{hand_type}_hand_3d_joints.pkl")
    save_results(joints_3d, output_path)
    print(f"3D joints saved to {output_path}")

    hand_type = "right"  # or "left"
    
    # Reconstruct 3D joints
    joints_3d = triangulate_hand_joints(root, cam_ids, hand_type)
    
    # Save results
    output_path = os.path.join(root, f"{hand_type}_hand_3d_joints.pkl")
    save_results(joints_3d, output_path)
    print(f"3D joints saved to {output_path}")