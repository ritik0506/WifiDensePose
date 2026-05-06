"""
Loss Functions for Pose Estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List


# COCO skeleton bone pairs
SKELETON_BONES = [
    (0, 1), (0, 2),      # Nose to eyes
    (1, 3), (2, 4),      # Eyes to ears
    (5, 6),              # Shoulders
    (5, 7), (7, 9),      # Left arm
    (6, 8), (8, 10),     # Right arm
    (5, 11), (6, 12),    # Torso
    (11, 12),            # Hips
    (11, 13), (13, 15),  # Left leg
    (12, 14), (14, 16),  # Right leg
]


class KeypointLoss(nn.Module):
    """Combined L1 and L2 loss for keypoint regression."""
    
    def __init__(self, l1_weight: float = 1.0, l2_weight: float = 0.5):
        super().__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted keypoints (B, J, 3)
            target: Ground truth keypoints (B, J, 3)
            mask: Optional visibility mask (B, J)
        """
        l1 = F.l1_loss(pred, target, reduction='none')
        l2 = F.mse_loss(pred, target, reduction='none')
        
        if mask is not None:
            mask = mask.unsqueeze(-1).expand_as(l1)
            l1 = (l1 * mask).sum() / (mask.sum() + 1e-8)
            l2 = (l2 * mask).sum() / (mask.sum() + 1e-8)
        else:
            l1 = l1.mean()
            l2 = l2.mean()
        
        return self.l1_weight * l1 + self.l2_weight * l2


class BoneLengthLoss(nn.Module):
    """
    Bone length consistency loss.
    
    Encourages predicted skeleton to have consistent bone lengths.
    """
    
    def __init__(self, bones: List[Tuple[int, int]] = None):
        super().__init__()
        self.bones = bones or SKELETON_BONES
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted keypoints (B, J, 3)
            target: Ground truth keypoints (B, J, 3)
        """
        loss = 0.0
        
        for i, j in self.bones:
            pred_bone = torch.norm(pred[:, i] - pred[:, j], dim=-1)
            target_bone = torch.norm(target[:, i] - target[:, j], dim=-1)
            loss += F.l1_loss(pred_bone, target_bone)
        
        return loss / len(self.bones)


class TemporalSmoothLoss(nn.Module):
    """
    Temporal smoothness loss for sequential predictions.
    
    Penalizes large changes between consecutive frames.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, pred_sequence: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_sequence: Predictions over time (B, T, J, 3)
        """
        if pred_sequence.dim() == 3:
            # Single frame, no temporal loss
            return torch.tensor(0.0, device=pred_sequence.device)
        
        # Velocity (first derivative)
        velocity = pred_sequence[:, 1:] - pred_sequence[:, :-1]
        
        # Acceleration (second derivative)
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        
        # Penalize large accelerations
        return acceleration.pow(2).mean()


class WiFiDensePoseLoss(nn.Module):
    """
    Combined loss function for WiFiDensePose training.
    """
    
    def __init__(
        self,
        keypoint_l1_weight: float = 1.0,
        keypoint_l2_weight: float = 0.5,
        bone_weight: float = 0.3,
        temporal_weight: float = 0.2,
        confidence_weight: float = 0.1
    ):
        super().__init__()
        
        self.weights = {
            'keypoint': keypoint_l1_weight + keypoint_l2_weight,
            'bone': bone_weight,
            'temporal': temporal_weight,
            'confidence': confidence_weight
        }
        
        self.keypoint_loss = KeypointLoss(keypoint_l1_weight, keypoint_l2_weight)
        self.bone_loss = BoneLengthLoss()
        self.temporal_loss = TemporalSmoothLoss()
        self.confidence_loss = nn.BCELoss()
    
    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred: Model predictions with 'keypoints_3d' and 'confidence'
            target: Ground truth with 'keypoints_3d' and optional 'visibility'
        """
        losses = {}
        
        # Keypoint regression loss
        kp_loss = self.keypoint_loss(
            pred['keypoints_3d'],
            target['keypoints_3d'],
            target.get('visibility')
        )
        losses['keypoint'] = kp_loss.item()
        
        # Bone length consistency
        bone_loss = self.bone_loss(pred['keypoints_3d'], target['keypoints_3d'])
        losses['bone'] = bone_loss.item()
        
        # Temporal smoothness (if applicable)
        temporal_loss = self.temporal_loss(pred['keypoints_3d'])
        losses['temporal'] = temporal_loss.item()
        
        # Confidence prediction
        if 'visibility' in target:
            conf_loss = self.confidence_loss(
                pred['confidence'],
                target['visibility'].float()
            )
            losses['confidence'] = conf_loss.item()
        else:
            conf_loss = torch.tensor(0.0, device=pred['confidence'].device)
            losses['confidence'] = 0.0
        
        # Weighted total
        total = (
            self.weights['keypoint'] * kp_loss +
            self.weights['bone'] * bone_loss +
            self.weights['temporal'] * temporal_loss +
            self.weights['confidence'] * conf_loss
        )
        
        losses['total'] = total.item()
        
        return total, losses
