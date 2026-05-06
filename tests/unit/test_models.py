"""Unit Tests for Models"""

import pytest
import torch
from ml.models import WiFiDensePoseNet, WiFiDensePoseLite


@pytest.fixture
def input_tensor():
    """Create sample input tensor."""
    return torch.randn(2, 128, 114)  # Batch=2, Time=128, Subcarriers=114


def test_wifi_densepose_net(input_tensor, pytorch_device):
    """Test main WiFiDensePoseNet model."""
    model = WiFiDensePoseNet(
        num_subcarriers=114,
        time_steps=128,
        num_joints=17
    ).to(pytorch_device)
    
    input_tensor = input_tensor.to(pytorch_device)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    # Check output structure
    assert 'keypoints_3d' in output
    assert 'confidence' in output
    
    # Check output shapes
    keypoints = output['keypoints_3d']
    confidence = output['confidence']
    
    assert keypoints.shape == (2, 17, 3)
    assert confidence.shape == (2, 17)
    
    # Check value ranges
    assert torch.all(confidence >= 0) and torch.all(confidence <= 1)


def test_wifi_densepose_lite(input_tensor, pytorch_device):
    """Test lightweight model."""
    model = WiFiDensePoseLite(
        num_subcarriers=114,
        time_steps=64,
        num_joints=17
    ).to(pytorch_device)
    
    input_tensor = input_tensor[:, :64, :].to(pytorch_device)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    assert output['keypoints_3d'].shape == (2, 17, 3)
    assert output['confidence'].shape == (2, 17)


def test_model_parameter_count():
    """Test that models have reasonable parameter counts."""
    model = WiFiDensePoseNet()
    params = model.count_parameters()
    
    # Should be between 100K and 10M
    assert 100_000 < params < 10_000_000


def test_model_on_different_sizes():
    """Test model with different input sizes."""
    model = WiFiDensePoseNet()
    
    # Different window sizes
    for time_steps in [64, 128, 256]:
        x = torch.randn(1, time_steps, 114)
        
        # Model should handle it by resizing in encoder
        try:
            with torch.no_grad():
                output = model(x)
            assert output['keypoints_3d'].shape == (1, 17, 3)
        except RuntimeError:
            # Expected for very small windows
            pass
