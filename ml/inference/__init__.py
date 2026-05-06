"""
WiFiDensePose Inference Module
"""

from .predictor import PosePredictor
from .postprocessing import smooth_poses, enforce_bone_constraints

__all__ = [
    "PosePredictor",
    "smooth_poses",
    "enforce_bone_constraints",
]
