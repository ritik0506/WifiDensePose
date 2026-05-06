"""
WiFiDensePose Neural Network

Main model for CSI to dense pose estimation.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from .backbone import SpatialEncoder, TemporalEncoder
from .attention import MultiHeadSelfAttention
from .pose_head import PoseRegressionHead


class WiFiDensePoseNet(nn.Module):
    """
    WiFi CSI to Dense Pose Estimation Network.
    
    Architecture:
    1. Spatial Encoder: Extract subcarrier patterns via 2D CNN
    2. Temporal Encoder: Capture motion dynamics via BiLSTM
    3. Self-Attention: Focus on pose-relevant temporal features
    4. Pose Head: Regress 3D keypoints
    """
    
    def __init__(
        self,
        num_subcarriers: int = 114,
        time_steps: int = 128,
        num_joints: int = 17,
        spatial_channels: list = None,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.3
    ):
        """
        Initialize WiFiDensePoseNet.
        
        Args:
            num_subcarriers: Number of CSI subcarriers
            time_steps: Temporal window size
            num_joints: Number of pose keypoints (COCO: 17)
            spatial_channels: Conv channel progression
            hidden_dim: LSTM hidden dimension
            num_heads: Attention heads
            dropout: Dropout rate
        """
        super().__init__()
        
        if spatial_channels is None:
            spatial_channels = [32, 64, 128]
        
        self.num_subcarriers = num_subcarriers
        self.time_steps = time_steps
        self.num_joints = num_joints
        
        # Spatial feature extraction
        self.spatial_encoder = SpatialEncoder(
            in_channels=1,
            channels=spatial_channels,
            dropout=dropout
        )
        
        # Calculate spatial encoder output size
        spatial_out_size = spatial_channels[-1] * (num_subcarriers // 4)
        
        # Temporal feature extraction
        self.temporal_encoder = TemporalEncoder(
            input_size=spatial_out_size,
            hidden_size=hidden_dim,
            num_layers=2,
            dropout=dropout,
            bidirectional=True
        )
        
        # Self-attention
        attention_dim = hidden_dim * 2  # Bidirectional
        self.attention = MultiHeadSelfAttention(
            embed_dim=attention_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Pose regression head
        self.pose_head = PoseRegressionHead(
            input_dim=attention_dim,
            hidden_dim=256,
            num_joints=num_joints,
            dropout=dropout
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input CSI tensor (B, T, S) or (B, 1, T, S)
            return_features: Whether to return intermediate features
            
        Returns:
            Dict with 'keypoints_3d' (B, J, 3) and 'confidence' (B, J)
        """
        # Ensure 4D input: (B, C, T, S)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        B, C, T, S = x.shape
        
        # Spatial encoding: (B, C, T, S) -> (B, C', T, S')
        spatial_features = self.spatial_encoder(x)
        
        # Reshape for temporal encoding: (B, T, C' * S')
        B, C_out, T_out, S_out = spatial_features.shape
        temporal_input = spatial_features.permute(0, 2, 1, 3).reshape(B, T_out, -1)
        
        # Temporal encoding: (B, T, hidden*2)
        temporal_features = self.temporal_encoder(temporal_input)
        
        # Self-attention: (B, T, hidden*2) -> (B, hidden*2)
        attended = self.attention(temporal_features)
        
        # Pose regression
        output = self.pose_head(attended)
        
        if return_features:
            output['spatial_features'] = spatial_features
            output['temporal_features'] = temporal_features
            output['attended_features'] = attended
        
        return output
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @classmethod
    def from_config(cls, config: dict) -> 'WiFiDensePoseNet':
        """Create model from config dict."""
        return cls(
            num_subcarriers=config.get('num_subcarriers', 114),
            time_steps=config.get('time_steps', 128),
            num_joints=config.get('num_joints', 17),
            spatial_channels=config.get('spatial_channels'),
            hidden_dim=config.get('hidden_dim', 256),
            num_heads=config.get('num_heads', 8),
            dropout=config.get('dropout', 0.3)
        )


class WiFiDensePoseLite(nn.Module):
    """
    Lightweight version for edge deployment.
    
    Reduced complexity for real-time inference on
    resource-constrained devices.
    """
    
    def __init__(
        self,
        num_subcarriers: int = 114,
        time_steps: int = 64,
        num_joints: int = 17
    ):
        super().__init__()
        
        self.num_joints = num_joints
        
        # Simplified 1D CNN encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(time_steps, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            
            nn.Flatten()
        )
        
        # Simple MLP head
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_joints * 4)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: (B, T, S) -> (B, T, S) for Conv1d
        features = self.encoder(x)
        output = self.head(features)
        
        output = output.view(-1, self.num_joints, 4)
        
        return {
            'keypoints_3d': output[:, :, :3],
            'confidence': torch.sigmoid(output[:, :, 3])
        }
