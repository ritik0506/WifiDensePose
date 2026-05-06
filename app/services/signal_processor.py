"""
Signal Processing Service
"""

import numpy as np
from scipy.signal import butter, filtfilt
from collections import deque
from typing import Optional, List


class SignalProcessor:
    """Real-time signal processing for CSI data."""
    
    def __init__(
        self,
        order: int = 4,
        cutoff: float = 0.1,
        buffer_size: int = 50
    ):
        self.order = order
        self.cutoff = cutoff
        self.buffer_size = buffer_size
        
        # Create filter coefficients
        self.b, self.a = butter(order, cutoff, btype='low', analog=False)
        
        # Rolling buffer
        self.buffer: deque = deque(maxlen=buffer_size)
    
    def add_sample(self, sample: List[float]) -> Optional[np.ndarray]:
        """
        Add sample and return filtered data if buffer is full.
        
        Args:
            sample: Single CSI amplitude sample
            
        Returns:
            Filtered sample or None if buffer not ready
        """
        self.buffer.append(sample)
        
        if len(self.buffer) >= self.buffer_size:
            return self.get_filtered()
        return None
    
    def get_filtered(self) -> np.ndarray:
        """Get filtered version of buffer contents."""
        data = np.array(list(self.buffer))
        
        min_samples = 3 * max(len(self.b), len(self.a))
        if len(data) < min_samples:
            return data[-1]
        
        try:
            filtered = filtfilt(self.b, self.a, data, axis=0, padtype='even')
            return filtered[-1]
        except ValueError:
            return data[-1]
    
    def get_window(self) -> Optional[np.ndarray]:
        """Get current buffer as numpy array."""
        if len(self.buffer) < self.buffer_size:
            return None
        return np.array(list(self.buffer))
    
    def reset(self) -> None:
        """Clear buffer."""
        self.buffer.clear()
