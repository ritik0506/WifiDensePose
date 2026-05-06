"""
Pydantic Models for API Requests
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class CSIDataRequest(BaseModel):
    """CSI data input for inference."""
    csi_data: List[float] = Field(..., description="CSI amplitude values")
    preprocess: bool = Field(default=True, description="Apply preprocessing")


class PoseKeypoint(BaseModel):
    """Single 3D keypoint."""
    x: float
    y: float
    z: float
    confidence: float


class PosePredictionRequest(BaseModel):
    """Request for pose prediction."""
    csi_window: List[List[float]] = Field(
        ..., 
        description="CSI data window (T, S)"
    )
    smooth: bool = Field(default=True, description="Apply temporal smoothing")
