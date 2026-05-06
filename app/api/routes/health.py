"""
Health Check Endpoints
"""

from fastapi import APIRouter, Depends
from app.core import get_settings, Settings
from app.api.models.responses import HealthResponse, StatusResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)):
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        service="WiFiDensePose API",
        version="1.0.0"
    )


@router.get("/status", response_model=StatusResponse)
async def get_status():
    """
    Get system status.
    
    Returns information about model, serial connection, and processing state.
    """
    # This will be populated by the global processor instance
    # in the main app
    return StatusResponse(
        model_loaded=False,
        serial_connected=False,
        is_running=False,
        samples_processed=0,
        connected_clients=0
    )
