"""
Encoder Backbones for CSI Feature Extraction
"""

import torch
import torch.nn as nn
from typing import List, Optional


class SpatialEncoder(nn.Module):
    """
    2D CNN for extracting spatial patterns from CSI subcarriers.
    
    Processes (B, 1, T, S) tensors where:
    - T: time steps
    - S: subcarriers
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        channels: List[int] = None,
        kernel_sizes: List[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if channels is None:
            channels = [32, 64, 128]
        if kernel_sizes is None:
            kernel_sizes = [(1, 5), (1, 3), (1, 3)]
        
        layers = []
        in_ch = in_channels
        
        for i, (out_ch, k_size) in enumerate(zip(channels, kernel_sizes)):
            padding = (k_size[0] // 2, k_size[1] // 2)
            
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=k_size, padding=padding),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
            
            # Pool along subcarrier dimension only
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)))
            
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))
            
            in_ch = out_ch
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class TemporalEncoder(nn.Module):
    """
    Bidirectional LSTM for capturing temporal dynamics.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[tuple] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, T, input_size)
            hidden: Optional initial hidden state
            
        Returns:
            Output tensor (B, T, hidden_size * num_directions)
        """
        output, _ = self.lstm(x, hidden)
        return self.dropout(output)


class TemporalConvEncoder(nn.Module):
    """
    Alternative: 1D Temporal Convolutional Network.
    
    More efficient than LSTM for long sequences.
    """
    
    def __init__(
        self,
        input_size: int,
        channels: List[int] = None,
        kernel_size: int = 3,
        dropout: float = 0.2
    ):
        super().__init__()
        
        if channels is None:
            channels = [128, 256, 512]
        
        layers = []
        in_ch = input_size
        
        for out_ch in channels:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, 
                         padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            in_ch = out_ch
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.encoder(x)
        # Back to (B, T, C)
        return x.permute(0, 2, 1)
