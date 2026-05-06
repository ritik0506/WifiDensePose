"""
Evaluation Metrics for Pose Estimation
"""

import numpy as np
import torch
from typing import Optional


def compute_mpjpe(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> float:
    """
    Mean Per Joint Position Error (MPJPE).
    
    Args:
        pred: Predicted keypoints (B, J, 3) or (J, 3)
        target: Ground truth keypoints (B, J, 3) or (J, 3)
        mask: Optional visibility mask
        
    Returns:
        MPJPE in same units as input (typically mm)
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    
    # Euclidean distance per joint
    dist = torch.norm(pred - target, dim=-1)  # (B, J)
    
    if mask is not None:
        dist = dist * mask
        mpjpe = dist.sum() / (mask.sum() + 1e-8)
    else:
        mpjpe = dist.mean()
    
    return mpjpe.item()


def compute_pa_mpjpe(
    pred: torch.Tensor,
    target: torch.Tensor
) -> float:
    """
    Procrustes-Aligned MPJPE (PA-MPJPE).
    
    Aligns prediction to target using Procrustes analysis
    before computing MPJPE. Removes global rotation/translation/scale.
    
    Args:
        pred: Predicted keypoints (B, J, 3)
        target: Ground truth keypoints (B, J, 3)
        
    Returns:
        PA-MPJPE value
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    
    pred_np = pred.cpu().numpy()
    target_np = target.cpu().numpy()
    
    total_error = 0.0
    count = 0
    
    for p, t in zip(pred_np, target_np):
        # Procrustes alignment
        aligned = _procrustes_align(p, t)
        error = np.linalg.norm(aligned - t, axis=-1).mean()
        total_error += error
        count += 1
    
    return total_error / count


def _procrustes_align(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Align prediction to target using Procrustes analysis.
    
    Args:
        pred: Predicted keypoints (J, 3)
        target: Target keypoints (J, 3)
        
    Returns:
        Aligned prediction (J, 3)
    """
    # Center both
    pred_centered = pred - pred.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    
    # Scale
    pred_scale = np.sqrt((pred_centered ** 2).sum())
    target_scale = np.sqrt((target_centered ** 2).sum())
    
    pred_normalized = pred_centered / (pred_scale + 1e-8)
    target_normalized = target_centered / (target_scale + 1e-8)
    
    # Rotation (SVD)
    H = pred_normalized.T @ target_normalized
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    # Handle reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Apply transformation
    aligned = (pred_normalized @ R) * target_scale + target.mean(axis=0)
    
    return aligned


def compute_pck(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 50.0,
    mask: Optional[torch.Tensor] = None
) -> float:
    """
    Percentage of Correct Keypoints (PCK).
    
    Args:
        pred: Predicted keypoints (B, J, 3)
        target: Ground truth keypoints (B, J, 3)
        threshold: Distance threshold in mm
        mask: Optional visibility mask
        
    Returns:
        PCK percentage (0-100)
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    
    # Distance per joint
    dist = torch.norm(pred - target, dim=-1)  # (B, J)
    correct = (dist < threshold).float()
    
    if mask is not None:
        correct = correct * mask
        pck = 100.0 * correct.sum() / (mask.sum() + 1e-8)
    else:
        pck = 100.0 * correct.mean()
    
    return pck.item()


def compute_pck_per_joint(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 50.0
) -> dict:
    """
    PCK computed per joint.
    
    Returns:
        Dict mapping joint index to PCK value
    """
    JOINT_NAMES = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]
    
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    
    dist = torch.norm(pred - target, dim=-1)  # (B, J)
    correct = (dist < threshold).float()
    
    pck_per_joint = {}
    for j, name in enumerate(JOINT_NAMES):
        pck_per_joint[name] = 100.0 * correct[:, j].mean().item()
    
    return pck_per_joint


def compute_velocity_error(
    pred_seq: torch.Tensor,
    target_seq: torch.Tensor
) -> float:
    """
    Mean velocity error for sequential predictions.
    
    Args:
        pred_seq: Predicted sequence (B, T, J, 3)
        target_seq: Ground truth sequence (B, T, J, 3)
        
    Returns:
        Mean velocity error
    """
    pred_vel = pred_seq[:, 1:] - pred_seq[:, :-1]
    target_vel = target_seq[:, 1:] - target_seq[:, :-1]
    
    vel_error = torch.norm(pred_vel - target_vel, dim=-1).mean()
    
    return vel_error.item()
