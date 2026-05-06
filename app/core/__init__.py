"""App core module"""

from .config import Settings, get_settings
from .dependencies import get_config

__all__ = ["Settings", "get_settings", "get_config"]
