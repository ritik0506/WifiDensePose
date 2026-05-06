"""
WiFiDensePose Training Module
"""

from .trainer import Trainer
from .losses import WiFiDensePoseLoss, KeypointLoss, BoneLengthLoss
from .metrics import compute_mpjpe, compute_pck, compute_pa_mpjpe

__all__ = [
    "Trainer",
    "WiFiDensePoseLoss",
    "KeypointLoss",
    "BoneLengthLoss",
    "compute_mpjpe",
    "compute_pck",
    "compute_pa_mpjpe",
]
