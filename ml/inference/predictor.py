"""
Inference Predictor for WiFiDensePose
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Union
import joblib

from ..models import WiFiDensePoseNet
from ..data.preprocessing import apply_butterworth_filter, normalize_csi
from .postprocessing import smooth_poses


class PosePredictor:
    """
    Inference wrapper for WiFiDensePose model.
    
    Handles preprocessing, inference, and postprocessing in one class.
    """
    
    def __init__(
        self,
        model_path: str,
        scaler_path: Optional[str] = None,
        device: str = None,
        smoothing_alpha: float = 0.7
    ):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to .pth model file
            scaler_path: Path to scaler (optional)
            device: 'cuda', 'cpu', or None for auto
            smoothing_alpha: Temporal smoothing factor
        """
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        
        # Load model
        self.model, self.config = self._load_model(model_path)
        self.model.eval()
        
        # Load scaler
        self.scaler = None
        if scaler_path and Path(scaler_path).exists():
            self.scaler = joblib.load(scaler_path)
        
        # Smoothing state
        self.smoothing_alpha = smoothing_alpha
        self.prev_pose = None
    
    def _load_model(self, path: str) -> tuple:
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        config = checkpoint.get('config', {})
        
        model = WiFiDensePoseNet(
            num_subcarriers=config.get('num_subcarriers', 114),
            time_steps=config.get('time_steps', 128),
            num_joints=config.get('num_joints', 17)
        )
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        
        return model, config
    
    def preprocess(
        self,
        csi_data: np.ndarray,
        filter_data: bool = True
    ) -> torch.Tensor:
        """
        Preprocess CSI data for inference.
        
        Args:
            csi_data: Raw CSI data (T, S) or (S,)
            filter_data: Whether to apply Butterworth filter
        """
        # Ensure 2D
        if csi_data.ndim == 1:
            csi_data = csi_data.reshape(1, -1)
        
        # Apply filter
        if filter_data and csi_data.shape[0] > 10:
            csi_data = apply_butterworth_filter(csi_data, cutoff=0.1)
        
        # Normalize
        if self.scaler is not None:
            csi_data = self.scaler.transform(csi_data)
        else:
            csi_data, _ = normalize_csi(csi_data, method='zscore')
        
        # Convert to tensor
        tensor = torch.tensor(csi_data, dtype=torch.float32)
        tensor = tensor.unsqueeze(0)  # Add batch dim
        
        return tensor.to(self.device)
    
    @torch.no_grad()
    def predict(
        self,
        csi_data: Union[np.ndarray, torch.Tensor],
        preprocess: bool = True,
        apply_smoothing: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Run inference on CSI data.
        
        Args:
            csi_data: Input CSI data
            preprocess: Whether to apply preprocessing
            apply_smoothing: Whether to apply temporal smoothing
            
        Returns:
            Dict with 'keypoints_3d', 'confidence', 'raw_keypoints'
        """
        # Preprocess
        if preprocess and isinstance(csi_data, np.ndarray):
            x = self.preprocess(csi_data)
        elif isinstance(csi_data, np.ndarray):
            x = torch.tensor(csi_data, dtype=torch.float32).unsqueeze(0)
            x = x.to(self.device)
        else:
            x = csi_data.to(self.device)
        
        # Inference
        output = self.model(x)
        
        keypoints = output['keypoints_3d'].cpu().numpy()[0]
        confidence = output['confidence'].cpu().numpy()[0]
        
        raw_keypoints = keypoints.copy()
        
        # Temporal smoothing
        if apply_smoothing:
            keypoints = self._apply_smoothing(keypoints)
        
        return {
            'keypoints_3d': keypoints,
            'confidence': confidence,
            'raw_keypoints': raw_keypoints
        }
    
    def _apply_smoothing(self, keypoints: np.ndarray) -> np.ndarray:
        """Apply exponential moving average smoothing."""
        if self.prev_pose is None:
            self.prev_pose = keypoints
            return keypoints
        
        smoothed = (
            self.smoothing_alpha * keypoints +
            (1 - self.smoothing_alpha) * self.prev_pose
        )
        self.prev_pose = smoothed
        
        return smoothed
    
    def reset_smoothing(self) -> None:
        """Reset smoothing state."""
        self.prev_pose = None
    
    def predict_batch(
        self,
        csi_batch: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Run batch inference.
        
        Args:
            csi_batch: Batch of CSI data (B, T, S)
            
        Returns:
            Dict with batched results
        """
        x = torch.tensor(csi_batch, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            output = self.model(x)
        
        return {
            'keypoints_3d': output['keypoints_3d'].cpu().numpy(),
            'confidence': output['confidence'].cpu().numpy()
        }


class StreamingPredictor(PosePredictor):
    """
    Predictor optimized for streaming/real-time inference.
    
    Maintains a rolling buffer and provides predictions at each new sample.
    """
    
    def __init__(
        self,
        model_path: str,
        buffer_size: int = 128,
        **kwargs
    ):
        super().__init__(model_path, **kwargs)
        
        self.buffer_size = buffer_size
        self.buffer = []
    
    def add_sample(self, csi_sample: np.ndarray) -> Optional[Dict]:
        """
        Add a single CSI sample and return prediction if buffer is full.
        
        Args:
            csi_sample: Single CSI sample (S,)
            
        Returns:
            Prediction dict if buffer is full, else None
        """
        self.buffer.append(csi_sample)
        
        # Trim buffer
        if len(self.buffer) > self.buffer_size:
            self.buffer = self.buffer[-self.buffer_size:]
        
        # Return prediction when buffer is full
        if len(self.buffer) >= self.buffer_size:
            csi_data = np.array(self.buffer)
            return self.predict(csi_data, preprocess=True, apply_smoothing=True)
        
        return None
    
    def clear_buffer(self) -> None:
        """Clear the sample buffer."""
        self.buffer = []
        self.reset_smoothing()
