"""Unit Tests for Preprocessing"""

import pytest
import numpy as np
from ml.data.preprocessing import (
    extract_amplitude_phase,
    apply_butterworth_filter,
    normalize_csi,
    remove_outliers,
)


def test_extract_amplitude_phase():
    """Test I/Q to amplitude/phase conversion."""
    # Create test data: 10 samples, 5 subcarriers (10 I/Q pairs)
    csi_raw = np.random.randn(10, 10).astype(np.float32)
    
    amplitude, phase = extract_amplitude_phase(csi_raw)
    
    assert amplitude.shape == (10, 5)
    assert phase.shape == (10, 5)
    assert np.all(amplitude >= 0)
    assert np.all(np.abs(phase) <= np.pi)


def test_butterworth_filter():
    """Test low-pass filtering."""
    # Create test signal
    t = np.arange(100)
    signal = np.sin(0.1 * t) + 0.5 * np.sin(0.5 * t)
    signal = signal.reshape(-1, 1)
    
    filtered = apply_butterworth_filter(signal, cutoff=0.1)
    
    assert filtered.shape == signal.shape
    assert not np.any(np.isnan(filtered))


def test_normalize_csi():
    """Test normalization."""
    data = np.random.randn(10, 5).astype(np.float32)
    
    # Z-score normalization
    normalized, params = normalize_csi(data, method='zscore')
    
    assert normalized.shape == data.shape
    assert np.abs(normalized.mean()) < 1e-5
    assert np.abs(normalized.std() - 1.0) < 1e-5


def test_remove_outliers():
    """Test outlier removal."""
    data = np.random.randn(100, 5).astype(np.float32)
    # Add some outliers
    data[10, 2] = 100.0
    data[50, 3] = -100.0
    
    cleaned = remove_outliers(data, threshold=3.0)
    
    assert cleaned.shape == data.shape
    assert np.abs(cleaned[10, 2]) < 100.0
    assert np.abs(cleaned[50, 3]) < 100.0
