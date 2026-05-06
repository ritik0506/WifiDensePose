"""
Pydantic Models for API Responses
"""

from pydantic import BaseModel
from typing import List, Dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    service: str
    version: str


class StatusResponse(BaseModel):
    """System status response."""
    model_loaded: bool
    serial_connected: bool
    is_running: bool
    samples_processed: int
    connected_clients: int


class PoseKeypoint(BaseModel):
    """Single 3D keypoint with confidence."""
    x: float
    y: float
    z: float
    confidence: float


class PosePredictionResponse(BaseModel):
    """Pose prediction response."""
    timestamp: float
    keypoints: List[PoseKeypoint]
    overall_confidence: float
    processing_time_ms: float


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: str
    timestamp: float
