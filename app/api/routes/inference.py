"""
Inference Endpoints
"""

import time
import numpy as np
from fastapi import APIRouter, HTTPException, Depends
from typing import Dict

router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/predict")
async def predict_pose(csi_data: Dict) -> Dict:
    """
    Run inference on CSI data.
    
    Args:
        csi_data: Dictionary with 'csi_array' (list of floats)
        
    Returns:
        Prediction with keypoints and confidence
    """
    try:
        # This endpoint will use the global predictor instance
        # For now, return placeholder
        
        if 'csi_array' not in csi_data:
            raise HTTPException(status_code=400, detail="Missing 'csi_array'")
        
        return {
            "timestamp": time.time(),
            "keypoints": [],
            "confidence": 0.0,
            "processing_time_ms": 0.0
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/latest")
async def get_latest_prediction() -> Dict:
    """Get the latest prediction result."""
    return {
        "timestamp": time.time(),
        "keypoints": [],
        "confidence": 0.0
    }
