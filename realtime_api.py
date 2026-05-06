"""
FastAPI Backend for Real-Time WiFi Activity Recognition

Streams CSI-based activity predictions via WebSocket using a pre-trained 1D-CNN model.
"""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from collections import deque
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import serial
import joblib
from scipy.signal import butter, filtfilt
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pydantic_settings import BaseSettings


# =============================================================================
# Configuration
# =============================================================================

class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Model paths
    model_path: str = "csi_cnn.pth"
    scaler_path: str = "csi_cnn_scaler.joblib"
    encoder_path: str = "csi_cnn_encoder.joblib"
    
    # Serial settings
    serial_port: str = "COM3"
    serial_baud: int = 115200
    serial_timeout: float = 1.0
    
    # Filter settings
    filter_order: int = 4
    filter_cutoff: float = 0.1
    buffer_size: int = 20  # Samples to buffer for filtering
    
    # WebSocket settings
    ws_fps: float = 10.0  # Target frames per second
    
    class Config:
        env_prefix = "CSI_"
        env_file = ".env"


settings = Settings()


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class PredictionResult:
    """Prediction result with metadata."""
    timestamp: float
    predicted_class: str
    confidence: float
    probabilities: dict
    csi_data: list


@dataclass
class SystemStatus:
    """System status information."""
    model_loaded: bool
    serial_connected: bool
    is_running: bool
    samples_processed: int
    connected_clients: int


# =============================================================================
# Model Manager
# =============================================================================

class ModelManager:
    """Manages the PyTorch model and preprocessors."""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.encoder = None
        self.device = None
        self.is_loaded = False
    
    def load(
        self,
        model_path: str,
        scaler_path: str,
        encoder_path: str
    ) -> None:
        """Load model and preprocessors."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Import model class (inline to avoid circular imports)
        from train_csi_cnn import LightweightCSICNN
        
        self.model = LightweightCSICNN(
            input_size=checkpoint['input_size'],
            num_classes=checkpoint['num_classes']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Load preprocessors
        self.scaler = joblib.load(scaler_path)
        self.encoder = joblib.load(encoder_path)
        
        self.is_loaded = True
        print(f"[OK] Model loaded on {self.device}")
        print(f"[OK] Classes: {self.encoder.classes_.tolist()}")
    
    def predict(self, features: np.ndarray) -> tuple[str, float, dict]:
        """
        Run inference on normalized features.
        
        Args:
            features: Normalized feature array (1, num_subcarriers)
            
        Returns:
            Tuple of (predicted_class, confidence, probabilities_dict)
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        with torch.no_grad():
            # Prepare input: (1, 1, num_subcarriers)
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            x = x.to(self.device)
            
            # Forward pass
            outputs = self.model(x)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
            # Get prediction
            pred_idx = np.argmax(probs)
            pred_class = self.encoder.classes_[pred_idx]
            confidence = float(probs[pred_idx])
            
            # Build probabilities dict
            prob_dict = {
                cls: float(probs[i]) 
                for i, cls in enumerate(self.encoder.classes_)
            }
            
            return pred_class, confidence, prob_dict
    
    def normalize(self, features: np.ndarray) -> np.ndarray:
        """Normalize features using the fitted scaler."""
        return self.scaler.transform(features.reshape(1, -1))[0]


# =============================================================================
# Serial CSI Reader
# =============================================================================

class CSIReader:
    """Handles serial communication with ESP32."""
    
    def __init__(
        self,
        port: str,
        baud_rate: int = 115200,
        timeout: float = 1.0
    ):
        self.port = port
        self.baud_rate = baud_rate
        self.timeout = timeout
        self.serial: Optional[serial.Serial] = None
        self.is_connected = False
    
    def connect(self) -> bool:
        """Establish serial connection."""
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.timeout
            )
            self.is_connected = True
            print(f"[OK] Serial connected to {self.port}")
            return True
        except serial.SerialException as e:
            print(f"[ERROR] Serial connection failed: {e}")
            self.is_connected = False
            return False
    
    def disconnect(self) -> None:
        """Close serial connection."""
        if self.serial and self.serial.is_open:
            self.serial.close()
        self.is_connected = False
        print("[OK] Serial disconnected")
    
    def read_line(self) -> Optional[str]:
        """Read a single line from serial (blocking)."""
        if not self.is_connected or not self.serial:
            return None
        try:
            line = self.serial.readline()
            if line:
                return line.decode('utf-8', errors='ignore').strip()
        except serial.SerialException:
            self.is_connected = False
        return None
    
    @staticmethod
    def parse_csi(line: str) -> Optional[list[float]]:
        """Parse CSI amplitude values from ESP32 output."""
        if not line or "CSI_DATA" not in line:
            return None
        
        import re
        match = re.search(r'\[([^\]]+)\]', line)
        if match:
            values_str = match.group(1)
            try:
                raw_values = [int(v.strip()) for v in values_str.split(',') 
                             if v.strip().lstrip('-').isdigit()]
                # Convert I/Q pairs to amplitude
                if len(raw_values) % 2 == 0:
                    amplitudes = []
                    for i in range(0, len(raw_values), 2):
                        amp = np.sqrt(raw_values[i]**2 + raw_values[i+1]**2)
                        amplitudes.append(amp)
                    return amplitudes
                return [float(v) for v in raw_values]
            except ValueError:
                pass
        return None


# =============================================================================
# Signal Processor
# =============================================================================

class SignalProcessor:
    """Applies Butterworth filtering to CSI data."""
    
    def __init__(
        self,
        order: int = 4,
        cutoff: float = 0.1,
        buffer_size: int = 20
    ):
        self.order = order
        self.cutoff = cutoff
        self.buffer_size = buffer_size
        self.b, self.a = butter(order, cutoff, btype='low', analog=False)
        self.buffer: deque = deque(maxlen=buffer_size)
    
    def add_sample(self, sample: list[float]) -> Optional[np.ndarray]:
        """
        Add a sample to the buffer and return filtered data if ready.
        
        Returns:
            Filtered sample array or None if buffer not full
        """
        self.buffer.append(sample)
        
        if len(self.buffer) >= self.buffer_size:
            data = np.array(list(self.buffer))
            try:
                filtered = filtfilt(self.b, self.a, data, axis=0, padtype='even')
                return filtered[-1]  # Return most recent filtered sample
            except ValueError:
                return data[-1]  # Return unfiltered if filtfilt fails
        return None
    
    def reset(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()


# =============================================================================
# WebSocket Connection Manager
# =============================================================================

class ConnectionManager:
    """Manages WebSocket connections."""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    
    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WS] Client connected. Total: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"[WS] Client disconnected. Total: {len(self.active_connections)}")
    
    async def broadcast(self, message: dict) -> None:
        """Broadcast message to all connected clients."""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        
        for conn in disconnected:
            self.disconnect(conn)
    
    @property
    def client_count(self) -> int:
        return len(self.active_connections)


# =============================================================================
# Background CSI Processing Task
# =============================================================================

class CSIProcessor:
    """Background processor for CSI data."""
    
    def __init__(
        self,
        model_manager: ModelManager,
        csi_reader: CSIReader,
        signal_processor: SignalProcessor,
        connection_manager: ConnectionManager
    ):
        self.model = model_manager
        self.reader = csi_reader
        self.processor = signal_processor
        self.ws_manager = connection_manager
        
        self.is_running = False
        self.samples_processed = 0
        self.latest_result: Optional[PredictionResult] = None
        
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._task: Optional[asyncio.Task] = None
    
    def _read_serial_sync(self) -> Optional[list[float]]:
        """Synchronous serial read (runs in thread pool)."""
        line = self.reader.read_line()
        if line:
            return self.reader.parse_csi(line)
        return None
    
    async def _process_loop(self) -> None:
        """Main processing loop."""
        loop = asyncio.get_event_loop()
        target_interval = 1.0 / settings.ws_fps
        
        while self.is_running:
            start_time = time.time()
            
            try:
                # Read from serial in thread pool to avoid blocking
                csi_raw = await loop.run_in_executor(
                    self._executor, self._read_serial_sync
                )
                
                if csi_raw is None:
                    await asyncio.sleep(0.01)
                    continue
                
                # Apply filter
                filtered = self.processor.add_sample(csi_raw)
                if filtered is None:
                    continue
                
                # Normalize and predict
                normalized = self.model.normalize(filtered)
                pred_class, confidence, probs = self.model.predict(normalized)
                
                self.samples_processed += 1
                
                # Create result
                result = PredictionResult(
                    timestamp=time.time(),
                    predicted_class=pred_class,
                    confidence=confidence,
                    probabilities=probs,
                    csi_data=filtered.tolist()
                )
                self.latest_result = result
                
                # Broadcast to WebSocket clients
                if self.ws_manager.client_count > 0:
                    await self.ws_manager.broadcast(asdict(result))
                
            except Exception as e:
                print(f"[ERROR] Processing error: {e}")
            
            # Rate limiting
            elapsed = time.time() - start_time
            sleep_time = target_interval - elapsed
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
    
    async def start(self) -> None:
        """Start the background processing task."""
        if self.is_running:
            return
        
        if not self.reader.is_connected:
            self.reader.connect()
        
        self.is_running = True
        self._task = asyncio.create_task(self._process_loop())
        print("[OK] CSI processor started")
    
    async def stop(self) -> None:
        """Stop the background processing task."""
        self.is_running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.reader.disconnect()
        self._executor.shutdown(wait=False)
        print("[OK] CSI processor stopped")
    
    def get_status(self) -> SystemStatus:
        """Get current system status."""
        return SystemStatus(
            model_loaded=self.model.is_loaded,
            serial_connected=self.reader.is_connected,
            is_running=self.is_running,
            samples_processed=self.samples_processed,
            connected_clients=self.ws_manager.client_count
        )


# =============================================================================
# FastAPI Application
# =============================================================================

# Global instances
model_manager = ModelManager()
csi_reader = CSIReader(
    port=settings.serial_port,
    baud_rate=settings.serial_baud,
    timeout=settings.serial_timeout
)
signal_processor = SignalProcessor(
    order=settings.filter_order,
    cutoff=settings.filter_cutoff,
    buffer_size=settings.buffer_size
)
ws_manager = ConnectionManager()
csi_processor = CSIProcessor(
    model_manager, csi_reader, signal_processor, ws_manager
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    print("[INFO] Starting WiFi Activity Recognition API")
    
    # Load model
    try:
        model_manager.load(
            settings.model_path,
            settings.scaler_path,
            settings.encoder_path
        )
    except Exception as e:
        print(f"[WARN] Model loading failed: {e}")
        print("[WARN] API will start but inference won't work until model is loaded")
    
    # Start CSI processor
    try:
        await csi_processor.start()
    except Exception as e:
        print(f"[WARN] CSI processor failed to start: {e}")
    
    yield
    
    # Shutdown
    await csi_processor.stop()
    print("[INFO] Shutdown complete")


app = FastAPI(
    title="WiFi Activity Recognition API",
    description="Real-time activity classification using WiFi CSI and 1D-CNN",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# API Endpoints
# =============================================================================

class StatusResponse(BaseModel):
    model_loaded: bool
    serial_connected: bool
    is_running: bool
    samples_processed: int
    connected_clients: int


class PredictionResponse(BaseModel):
    timestamp: float
    predicted_class: str
    confidence: float
    probabilities: dict


@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "WiFi Activity Recognition"}


@app.get("/status", response_model=StatusResponse, tags=["System"])
async def get_status():
    """Get system status."""
    status = csi_processor.get_status()
    return StatusResponse(**asdict(status))


@app.get("/prediction", response_model=PredictionResponse, tags=["Inference"])
async def get_latest_prediction():
    """Get the latest prediction result."""
    if csi_processor.latest_result is None:
        raise HTTPException(status_code=404, detail="No prediction available yet")
    
    result = csi_processor.latest_result
    return PredictionResponse(
        timestamp=result.timestamp,
        predicted_class=result.predicted_class,
        confidence=result.confidence,
        probabilities=result.probabilities
    )


@app.get("/classes", tags=["Model"])
async def get_classes():
    """Get available activity classes."""
    if not model_manager.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"classes": model_manager.encoder.classes_.tolist()}


@app.post("/processor/start", tags=["System"])
async def start_processor():
    """Start the CSI processor."""
    if not model_manager.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    await csi_processor.start()
    return {"status": "started"}


@app.post("/processor/stop", tags=["System"])
async def stop_processor():
    """Stop the CSI processor."""
    await csi_processor.stop()
    return {"status": "stopped"}


# =============================================================================
# WebSocket Endpoint
# =============================================================================

@app.websocket("/ws/activity")
async def websocket_activity(websocket: WebSocket):
    """
    WebSocket endpoint for real-time activity predictions.
    
    Streams JSON messages with format:
    {
        "timestamp": 1234567890.123,
        "predicted_class": "walking",
        "confidence": 0.95,
        "probabilities": {"walking": 0.95, "standing": 0.03, "empty": 0.02},
        "csi_data": [1.2, 3.4, ...]
    }
    """
    await ws_manager.connect(websocket)
    
    try:
        while True:
            # Keep connection alive, handle incoming messages
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=30.0
                )
                # Handle ping/pong or commands
                if data == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                # Send keepalive
                await websocket.send_json({"type": "keepalive"})
    
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] Error: {e}")
    finally:
        ws_manager.disconnect(websocket)


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "realtime_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
