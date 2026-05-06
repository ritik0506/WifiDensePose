"""Pytest Configuration and Fixtures"""

import pytest
import torch
import numpy as np
from pathlib import Path


@pytest.fixture
def sample_csi_data():
    """Sample CSI data for testing."""
    # Shape: (128, 114) - 128 time steps, 114 subcarriers
    return np.random.randn(128, 114).astype(np.float32)


@pytest.fixture
def sample_pose_data():
    """Sample pose data (17 joints × 3 coordinates)."""
    return np.random.randn(17, 3).astype(np.float32)


@pytest.fixture
def sample_batch():
    """Sample batch for testing."""
    csi = torch.randn(4, 128, 114)  # Batch size 4
    pose = torch.randn(4, 17, 3)
    return csi, pose


@pytest.fixture
def test_data_dir(tmp_path):
    """Create temporary test data directory."""
    return tmp_path / "test_data"


@pytest.fixture(scope="session")
def pytorch_device():
    """Get appropriate PyTorch device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
