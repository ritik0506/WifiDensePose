"""
Application Configuration
"""

from pydantic_settings import BaseSettings
from typing import Optional
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # API
    app_name: str = "WiFiDensePose API"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Model paths
    model_path: str = "ml/models/weights/wifi_densepose.pth"
    scaler_path: str = "ml/models/weights/scaler.joblib"
    encoder_path: str = "ml/models/weights/encoder.joblib"
    
    # Serial settings
    serial_port: str = "COM3"
    serial_baud: int = 115200
    serial_timeout: float = 1.0
    
    # Processing
    filter_order: int = 4
    filter_cutoff: float = 0.1
    buffer_size: int = 128
    
    # WebSocket
    ws_fps: float = 10.0
    
    # CORS
    cors_origins: list = ["*"]
    
    class Config:
        env_prefix = "WIFI_"
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
