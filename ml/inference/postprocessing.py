"""
Post-processing utilities for pose predictions
"""

import numpy as np
from typing import List, Tuple, Optional


# Standard COCO skeleton
SKELETON_BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # Head
    (5, 6),  # Shoulders
    (5, 7), (7, 9),  # Left arm
    (6, 8), (8, 10),  # Right arm
    (5, 11), (6, 12),  # Torso
    (11, 12),  # Hips
    (11, 13), (13, 15),  # Left leg
    (12, 14), (14, 16),  # Right leg
]

# Typical bone length ratios (normalized to shoulder width)
BONE_LENGTH_RATIOS = {
    (5, 6): 1.0,     # Shoulder width (reference)
    (5, 7): 0.8,     # Upper arm
    (7, 9): 0.75,    # Forearm
    (6, 8): 0.8,
    (8, 10): 0.75,
    (11, 12): 0.6,   # Hip width
    (11, 13): 1.2,   # Upper leg
    (13, 15): 1.1,   # Lower leg
    (12, 14): 1.2,
    (14, 16): 1.1,
}


def smooth_poses(
    poses: np.ndarray,
    alpha: float = 0.5,
    method: str = 'ema'
) -> np.ndarray:
    """
    Apply temporal smoothing to pose sequence.
    
    Args:
        poses: Pose sequence (T, J, 3)
        alpha: Smoothing factor (higher = more smoothing)
        method: 'ema' (exponential moving average) or 'savgol'
        
    Returns:
        Smoothed poses
    """
    if method == 'ema':
        smoothed = np.zeros_like(poses)
        smoothed[0] = poses[0]
        
        for t in range(1, len(poses)):
            smoothed[t] = alpha * smoothed[t-1] + (1 - alpha) * poses[t]
        
        return smoothed
    
    elif method == 'savgol':
        from scipy.signal import savgol_filter
        
        window = min(11, len(poses) // 2 * 2 + 1)
        if window < 5:
            return poses
        
        smoothed = np.zeros_like(poses)
        for j in range(poses.shape[1]):
            for d in range(3):
                smoothed[:, j, d] = savgol_filter(
                    poses[:, j, d], window, 3
                )
        
        return smoothed
    
    return poses


def enforce_bone_constraints(
    keypoints: np.ndarray,
    reference_lengths: Optional[dict] = None,
    iterations: int = 3
) -> np.ndarray:
    """
    Enforce anatomical bone length constraints.
    
    Uses iterative projection to satisfy bone length constraints.
    
    Args:
        keypoints: Predicted keypoints (J, 3)
        reference_lengths: Dict of bone lengths {(i, j): length}
        iterations: Number of constraint projection iterations
        
    Returns:
        Constrained keypoints
    """
    if reference_lengths is None:
        # Estimate reference from shoulder width
        shoulder_width = np.linalg.norm(keypoints[5] - keypoints[6])
        reference_lengths = {
            bone: shoulder_width * ratio 
            for bone, ratio in BONE_LENGTH_RATIOS.items()
        }
    
    result = keypoints.copy()
    
    for _ in range(iterations):
        for (i, j), target_length in reference_lengths.items():
            if i >= len(result) or j >= len(result):
                continue
            
            bone_vec = result[j] - result[i]
            current_length = np.linalg.norm(bone_vec) + 1e-8
            
            # Scale to target length
            correction = (target_length - current_length) / current_length
            
            # Move both joints
            result[i] -= bone_vec * correction * 0.5
            result[j] += bone_vec * correction * 0.5
    
    return result


def filter_low_confidence(
    keypoints: np.ndarray,
    confidence: np.ndarray,
    threshold: float = 0.3,
    interpolate: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter out low-confidence keypoints.
    
    Args:
        keypoints: Predicted keypoints (J, 3)
        confidence: Confidence scores (J,)
        threshold: Minimum confidence threshold
        interpolate: Whether to interpolate from neighbors
        
    Returns:
        Tuple of (filtered keypoints, validity mask)
    """
    valid_mask = confidence >= threshold
    result = keypoints.copy()
    
    if interpolate:
        # For invalid joints, try to interpolate from skeleton neighbors
        neighbors = {
            0: [1, 2],      # Nose from eyes
            1: [0, 3],      # Left eye
            2: [0, 4],      # Right eye
            3: [1],         # Left ear
            4: [2],         # Right ear
            5: [6, 7, 11],  # Left shoulder
            6: [5, 8, 12],  # Right shoulder
            7: [5, 9],      # Left elbow
            8: [6, 10],     # Right elbow
            9: [7],         # Left wrist
            10: [8],        # Right wrist
            11: [5, 12, 13],  # Left hip
            12: [6, 11, 14],  # Right hip
            13: [11, 15],   # Left knee
            14: [12, 16],   # Right knee
            15: [13],       # Left ankle
            16: [14],       # Right ankle
        }
        
        for j in range(len(keypoints)):
            if not valid_mask[j] and j in neighbors:
                valid_neighbors = [
                    n for n in neighbors[j] 
                    if n < len(keypoints) and valid_mask[n]
                ]
                if valid_neighbors:
                    result[j] = np.mean(
                        [result[n] for n in valid_neighbors], 
                        axis=0
                    )
    
    return result, valid_mask


def convert_to_camera_coords(
    keypoints: np.ndarray,
    intrinsics: np.ndarray,
    depth_scale: float = 1.0
) -> np.ndarray:
    """
    Convert normalized coordinates to camera coordinates.
    
    Args:
        keypoints: Keypoints in normalized coords (J, 3)
        intrinsics: Camera intrinsic matrix (3, 3)
        depth_scale: Scale factor for depth
        
    Returns:
        Keypoints in camera coordinates
    """
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    
    x_norm, y_norm, z = keypoints[:, 0], keypoints[:, 1], keypoints[:, 2]
    
    x_cam = (x_norm - cx) * z * depth_scale / fx
    y_cam = (y_norm - cy) * z * depth_scale / fy
    z_cam = z * depth_scale
    
    return np.stack([x_cam, y_cam, z_cam], axis=-1)
