"""
FastAPI Dependencies
"""

from typing import Generator
from functools import lru_cache

from .config import Settings, get_settings


def get_config() -> Settings:
    """Dependency for getting app configuration."""
    return get_settings()
