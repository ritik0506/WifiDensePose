"""
Attention Mechanisms for WiFiDensePose
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention with temporal pooling.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        pooling: str = 'mean'
    ):
        super().__init__()
        
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.pooling = pooling
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, T, D)
            mask: Optional attention mask
            
        Returns:
            Pooled output (B, D)
        """
        # Self-attention
        attended, _ = self.attention(x, x, x, key_padding_mask=mask)
        
        # Residual connection + layer norm
        x = self.layer_norm(x + attended)
        
        # Temporal pooling
        if self.pooling == 'mean':
            return x.mean(dim=1)
        elif self.pooling == 'max':
            return x.max(dim=1)[0]
        elif self.pooling == 'last':
            return x[:, -1, :]
        else:
            return x.mean(dim=1)


class CrossAttention(nn.Module):
    """
    Cross-attention between CSI features and pose queries.
    
    Used for transformer-style pose decoding.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            query: Pose queries (B, J, D)
            key_value: CSI features (B, T, D)
            
        Returns:
            Updated pose queries (B, J, D)
        """
        # Cross-attention
        attended, _ = self.cross_attention(query, key_value, key_value)
        query = self.norm1(query + attended)
        
        # Feed-forward
        query = self.norm2(query + self.ffn(query))
        
        return query


class TemporalAttention(nn.Module):
    """
    Temporal attention for weighted aggregation of time steps.
    """
    
    def __init__(self, embed_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor (B, T, D)
            
        Returns:
            Tuple of (weighted output (B, D), attention weights (B, T))
        """
        # Compute attention scores
        scores = self.attention(x).squeeze(-1)  # (B, T)
        weights = F.softmax(scores, dim=1)
        
        # Weighted sum
        output = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (B, D)
        
        return output, weights
