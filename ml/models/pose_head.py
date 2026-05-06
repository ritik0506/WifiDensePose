"""
Pose Regression Heads
"""

import torch
import torch.nn as nn
from typing import Dict


class PoseRegressionHead(nn.Module):
    """
    MLP head for regressing 3D pose keypoints.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_joints: int = 17,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.num_joints = num_joints
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, num_joints * 4)  # x, y, z, conf
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Input features (B, D)
            
        Returns:
            Dict with 'keypoints_3d' (B, J, 3) and 'confidence' (B, J)
        """
        output = self.mlp(x)
        output = output.view(-1, self.num_joints, 4)
        
        return {
            'keypoints_3d': output[:, :, :3],
            'confidence': torch.sigmoid(output[:, :, 3])
        }


class HeatmapHead(nn.Module):
    """
    Heatmap-based pose head (alternative to direct regression).
    
    Outputs 2D heatmaps per joint which are then converted to coordinates.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_joints: int = 17,
        heatmap_size: int = 64
    ):
        super().__init__()
        
        self.num_joints = num_joints
        self.heatmap_size = heatmap_size
        
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_joints * heatmap_size * heatmap_size)
        )
        
        # Depth regression (separate head)
        self.depth_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_joints)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = x.shape[0]
        
        # Generate heatmaps
        heatmaps = self.decoder(x)
        heatmaps = heatmaps.view(B, self.num_joints, self.heatmap_size, self.heatmap_size)
        heatmaps = torch.softmax(heatmaps.view(B, self.num_joints, -1), dim=-1)
        heatmaps = heatmaps.view(B, self.num_joints, self.heatmap_size, self.heatmap_size)
        
        # Extract 2D coordinates from heatmaps
        coords_2d = self._soft_argmax(heatmaps)
        
        # Predict depth
        depth = self.depth_head(x)
        
        # Combine into 3D
        keypoints_3d = torch.cat([coords_2d, depth.unsqueeze(-1)], dim=-1)
        
        # Confidence from heatmap max values
        confidence = heatmaps.view(B, self.num_joints, -1).max(dim=-1)[0]
        
        return {
            'keypoints_3d': keypoints_3d,
            'confidence': confidence,
            'heatmaps': heatmaps
        }
    
    def _soft_argmax(self, heatmaps: torch.Tensor) -> torch.Tensor:
        """Differentiable argmax using soft-argmax."""
        B, J, H, W = heatmaps.shape
        device = heatmaps.device
        
        # Create coordinate grids
        y_coords = torch.linspace(0, 1, H, device=device).view(1, 1, H, 1)
        x_coords = torch.linspace(0, 1, W, device=device).view(1, 1, 1, W)
        
        # Soft argmax
        y = (heatmaps * y_coords).sum(dim=(2, 3))
        x = (heatmaps * x_coords).sum(dim=(2, 3))
        
        return torch.stack([x, y], dim=-1)
