# WiFiDensePose

WiFi-based dense human pose estimation using Channel State Information (CSI) and deep learning.

**Status**: ✅ Complete & Ready | **Version**: 1.0 | **Platform**: Windows (PowerShell)

---

## 📋 Table of Contents

1. [Quick Start (5 min)](#-quick-start-5-min)
2. [Project Structure](#-project-structure)
3. [Commands Reference](#-commands-reference)
4. [Windows Setup](#-windows-setup)
5. [Data Collection](#-data-collection)
6. [Training](#-training)
7. [Running the Application](#-running-the-application)
8. [Configuration](#-configuration)
9. [Architecture](#-architecture)
10. [Troubleshooting](#-troubleshooting)
11. [API Endpoints](#-api-endpoints)

---

## 🚀 Quick Start (5 min)

### Prerequisites
- **Python 3.10+** (https://www.python.org/downloads/)
- **Node.js 18+** (https://nodejs.org/)
- **PowerShell** (Windows)
- **ESP32** with CSI firmware (optional, for data collection)

### Installation

```powershell
cd D:\Project\WifiDensePose

# Step 1: Verify Installation
python verify_setup.py

# Step 2: Install Dependencies
.\run.ps1 install

# Step 3: Start Backend (Terminal 1)
.\run.ps1 api

# Step 4: Start Frontend (Terminal 2)
.\run.ps1 frontend

# Step 5: Open Browser
# http://localhost:3000
```

✅ **Done!** Dashboard is running.

---

## 📂 Project Structure

```
WifiDensePose/
│
├── 📁 ml/                          # Machine Learning Pipeline (20 files)
│   ├── data/                       # Data loading & preprocessing
│   │   ├── dataset.py              ├─ PyTorch datasets
│   │   ├── preprocessing.py        └─ CSI preprocessing
│   ├── models/                     # Neural network architectures
│   │   ├── wifi_densepose.py       ├─ Main 1D-CNN model
│   │   ├── backbone.py             ├─ Spatial & temporal encoders
│   │   ├── attention.py            └─ Attention mechanisms
│   ├── training/                   # Training orchestration
│   │   ├── trainer.py              ├─ Training loop
│   │   ├── losses.py               └─ Custom loss functions
│   ├── inference/                  # Real-time inference
│   │   ├── predictor.py            └─ Prediction wrapper
│   ├── configs/                    # Configuration files
│   │   └── base.yaml               └─ Training config
│   └── scripts/                    # Entry points
│       └── train.py                └─ Training script
│
├── 📁 app/                         # FastAPI Backend (13 files)
│   ├── api/                        # API endpoints
│   │   ├── main.py                 ├─ FastAPI app init
│   │   ├── routes/
│   │   │   ├── health.py           ├─ Health checks
│   │   │   ├── inference.py        ├─ Inference endpoint
│   │   │   └── websocket.py        └─ WebSocket handler
│   │   └── models/                 └─ Pydantic schemas
│   ├── core/                       # Configuration
│   │   ├── config.py               └─ Settings management
│   ├── services/                   # Business logic
│   │   ├── csi_reader.py           ├─ Serial CSI reader
│   │   ├── signal_processor.py     ├─ Butterworth filter
│   │   └── connection_manager.py   └─ WebSocket manager
│   └── workers/                    # Background tasks
│       └── csi_worker.py           └─ Async CSI processing
│
├── 📁 frontend/                    # React Dashboard (12 files)
│   ├── src/
│   │   ├── App.tsx                 ├─ Main app
│   │   ├── components/
│   │   │   └── ActivityDashboard.tsx   ├─ Status card + charts
│   │   ├── hooks/
│   │   │   └── useWebSocket.ts     └─ WebSocket hook
│   │   └── types/
│   │       └── index.ts            └─ TypeScript types
│   ├── package.json
│   ├── vite.config.ts              └─ Build configuration
│   └── tailwind.config.js          └─ Styling config
│
├── 📁 tools/                       # Utilities
│   └── csi_data_collector.py       └─ Data collection tool
│
├── 📁 tests/                       # Test Suite
│   ├── unit/
│   │   ├── test_preprocessing.py   ├─ Preprocessing tests
│   │   └── test_models.py          └─ Model tests
│   └── conftest.py                 └─ Pytest fixtures
│
├── 🔧 Root Configuration
│   ├── run.ps1                     ├─ PowerShell commands (Windows)
│   ├── run.bat                     ├─ Batch commands (Windows fallback)
│   ├── pyproject.toml              ├─ Python project config
│   ├── requirements.txt            ├─ Python dependencies
│   ├── .env.example                ├─ Environment template
│   ├── verify_setup.py             └─ Setup verification
│
└── 📚 docs/                        └─ Documentation folder
```

---

## 🎮 Commands Reference

### Installation & Setup

```powershell
# Verify installation
python verify_setup.py

# Install all dependencies
.\run.ps1 install

# Install development tools
.\run.ps1 install-dev
```

### Development

```powershell
# Run all tests
.\run.ps1 test

# Check code quality
.\run.ps1 lint

# Format code with black
.\run.ps1 format

# Clean build artifacts
.\run.ps1 clean
```

### Running Application

```powershell
# Start FastAPI backend (port 8000)
.\run.ps1 api

# Start React frontend (port 3000)
.\run.ps1 frontend

# API documentation at http://localhost:8000/docs
```

### Data Collection & Training

```powershell
# Collect training data
.\run.ps1 collect-data COM3 walking 120
.\run.ps1 collect-data COM3 standing 120
.\run.ps1 collect-data COM3 sitting 120

# Train model (requires training data)
python train_csi_cnn.py --data csi_data.csv --epochs 50
```

### Alternative: Manual Commands

```powershell
# Test
pytest tests/ -v

# Data collection
python tools/csi_data_collector.py --port COM3 --label walking --duration 60

# Training
python -m ml.scripts.train --config ml/configs/base.yaml

# API server
uvicorn app.api.main:app --host 0.0.0.0 --port 8000

# Frontend (from frontend/ directory)
npm run dev
```

---

## 🪟 Windows Setup

### Using PowerShell (Recommended)

1. **Open PowerShell as Administrator**
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```

2. **Install dependencies**
   ```powershell
   cd D:\Project\WifiDensePose
   .\run.ps1 install
   ```

3. **Verify installation**
   ```powershell
   python verify_setup.py
   ```

### Using Batch Files

```cmd
cd D:\Project\WifiDensePose
run.bat install
run.bat test
run.bat api
```

### Key Points

- ✅ Always run from project root: `D:\Project\WifiDensePose`
- ✅ Use two terminals: one for API, one for frontend
- ✅ Check `.env.example` for configuration
- ✅ Run `verify_setup.py` if something breaks

---

## 📊 Data Collection

### Prerequisites
- ESP32 with CSI firmware
- USB connection to computer
- Identify COM port (Device Manager)

### Collection Workflow

```powershell
# Activity 1: Walking (2 minutes)
.\run.ps1 collect-data COM3 walking 120

# Activity 2: Standing (2 minutes)
.\run.ps1 collect-data COM3 standing 120

# Activity 3: Sitting (2 minutes)
.\run.ps1 collect-data COM3 sitting 120

# Data is saved as: csi_data_walking_*.csv, etc.
```

### Data Features

- **Sampling Rate**: 100 Hz (ESP32 CSI-Tool)
- **Subcarriers**: 114 subcarriers (40 MHz mode)
- **Processing**: Butterworth 4th-order low-pass filter (cutoff 0.1 Hz)
- **Output**: CSV with timestamp, CSI amplitude, activity label

---

## 🧠 Training

### Quick Training (Activity Classification)

```powershell
# Requires: collected CSI data (.csv files)
# Time: 10-30 min on GPU, 1-2 hours on CPU

python train_csi_cnn.py \
    --data csi_data_walking_*.csv \
    --epochs 50 \
    --batch-size 32 \
    --learning-rate 0.001
```

### Full Training (Pose Estimation)

```powershell
# Requires: CSI data + pose ground truth annotations
# Time: 4-24 hours on GPU

python -m ml.scripts.train \
    --config ml/configs/base.yaml \
    --csi-data data/csi.csv \
    --pose-data data/poses.csv \
    --epochs 100
```

### Training Configuration

Edit `ml/configs/base.yaml`:

```yaml
model:
  name: wifi_densepose
  input_size: 114  # Subcarriers
  hidden_size: 256
  num_layers: 2

training:
  epochs: 50
  batch_size: 32
  learning_rate: 0.001
  
data:
  window_size: 128   # Samples per window
  overlap: 0.5       # 50% overlap
```

---

## 🎯 Running the Application

### 1. Terminal 1 - Backend API

```powershell
cd D:\Project\WifiDensePose
.\run.ps1 api
```

Expected output:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete
```

### 2. Terminal 2 - Frontend

```powershell
cd D:\Project\WifiDensePose
.\run.ps1 frontend
```

Expected output:
```
VITE v5.0.0 ready in 1234 ms
```

### 3. Open in Browser

- **Dashboard**: http://localhost:3000
- **API Docs**: http://localhost:8000/docs

### Dashboard UI

**Left Side**: Activity Status Card
- 🟢 Green = Empty
- 🟡 Yellow = Standing
- 🔴 Red = Walking

**Right Side**: Real-time Signal Chart
- Live CSI amplitude visualization
- Updates at 10 FPS
- Shows WiFi signal strength

**Top**: Connection Status
- 🟢 Connected = WebSocket OK
- 🔴 Disconnected = No data

---

## ⚙️ Configuration

### Environment Variables

Create `.env` file from `.env.example`:

```bash
# Serial Communication
WIFI_SERIAL_PORT=COM3
WIFI_SERIAL_BAUD=115200

# API Settings
WIFI_API_HOST=0.0.0.0
WIFI_API_PORT=8000
WIFI_WS_FPS=10                 # WebSocket frames per second

# Model
WIFI_MODEL_PATH=ml/models/weights/wifi_densepose.pth

# Frontend
WIFI_WS_URL=ws://localhost:8000/ws/activity

# Debugging
WIFI_DEBUG=false
```

### Key Configuration Files

- `app/core/config.py` - API configuration
- `ml/configs/base.yaml` - Training configuration
- `frontend/vite.config.ts` - Frontend build config
- `pyproject.toml` - Python dependencies

---

## 🏗️ Architecture

### Data Flow

```
ESP32 (100 Hz CSI)
    ↓
Serial USB (115200 baud)
    ↓
tools/csi_data_collector.py (Frame parsing)
    ↓
ml/data/preprocessing.py (Butterworth filter, normalize)
    ↓
ml/models/wifi_densepose.py (1D-CNN + BiLSTM + Attention)
    ↓
ml/inference/predictor.py (Smoothing, confidence)
    ↓
app/api/main.py (FastAPI server)
    ↓
app/api/routes/websocket.py (WebSocket streaming)
    ↓
frontend/src/App.tsx (React dashboard)
    ↓
Browser (Real-time visualization)
```

### Model Architecture

```
Input: CSI (Batch, Time=128, Subcarriers=114)
    ↓
Spatial Encoder (2D CNN)
  ├─ Conv2D: 1 → 32 filters
  ├─ Conv2D: 32 → 64 filters
  └─ MaxPool: Reduce subcarriers
    ↓
Temporal Encoder (BiLSTM)
  ├─ LSTM: forward direction
  └─ LSTM: backward direction
    ↓
Self-Attention (Multi-head)
  ├─ 8 attention heads
  └─ Aggregate temporal patterns
    ↓
Pose Head (MLP)
  ├─ Dense: hidden → 256
  ├─ ReLU activation
  └─ Output: 17 joints × (x, y, z, confidence)
```

### Key Components

| Component | Purpose | Location |
|-----------|---------|----------|
| **CSI Reader** | Parse serial data from ESP32 | `app/services/csi_reader.py` |
| **Signal Processor** | Apply Butterworth filter | `app/services/signal_processor.py` |
| **Model** | 1D-CNN for feature extraction | `ml/models/wifi_densepose.py` |
| **Trainer** | Training loop with validation | `ml/training/trainer.py` |
| **Predictor** | Real-time inference wrapper | `ml/inference/predictor.py` |
| **FastAPI** | REST API and WebSocket | `app/api/main.py` |
| **Dashboard** | React UI with live charts | `frontend/src/App.tsx` |

---

## 🚨 Troubleshooting

### Installation Issues

**Q: `.\run.ps1` command not found**

```powershell
# Solution: Enable PowerShell execution policy
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Q: Module not found errors**

```powershell
# Solution: Reinstall dependencies
.\run.ps1 install
pip install -r requirements.txt
```

**Q: `verify_setup.py` shows missing packages**

```powershell
# Solution: Install with pip
pip install torch scipy fastapi pydantic uvicorn pandas scikit-learn pytest joblib
```

### Runtime Issues

**Q: Port 8000 already in use**

```powershell
# Find process using port 8000
netstat -ano | findstr :8000

# Solution: Kill process or edit app/core/config.py to change port
# Or: Use different port: uvicorn app.api.main:app --port 9000
```

**Q: Port 3000 already in use**

```powershell
# Kill process using port 3000, then retry
.\run.ps1 frontend
```

**Q: WebSocket connection failed**

```powershell
# Check if API is running on port 8000
# Check if frontend can reach ws://localhost:8000/ws/activity
# Check browser console for errors
# Verify .env WIFI_WS_URL setting
```

**Q: No data from ESP32**

```powershell
# Check COM port: Device Manager
# Check baud rate: 115200
# Verify ESP32-CSI-Tool firmware
# Test: python tools/csi_data_collector.py --port COM3
```

### Development Issues

**Q: Tests failing**

```powershell
# Solution: Run with verbose output
pytest tests/ -v

# Run specific test
pytest tests/unit/test_models.py -v
```

**Q: Code lint errors**

```powershell
# Check style
.\run.ps1 lint

# Format code
.\run.ps1 format
```

**Q: Something not working?**

```powershell
# Comprehensive diagnostics
python verify_setup.py
```

---

## 🔌 API Endpoints

### Health & Status

```
GET /                        # Root endpoint
GET /health/                 # Health check
GET /health/status           # System status
```

### Inference

```
POST /inference/predict      # Run inference on input
GET /inference/latest        # Get latest prediction
```

### Real-time Streaming

```
WS /ws/activity              # Activity stream (10 FPS)
WS /ws/pose                  # Pose stream (when available)
```

### Documentation

```
GET /docs                    # Swagger UI
GET /redoc                   # ReDoc documentation
```

### Response Format

**Inference Response**
```json
{
  "activity": "walking",
  "confidence": 0.95,
  "csi_data": [100, 102, 105, ...],
  "timestamp": "2026-05-04T15:11:44Z"
}
```

**WebSocket Message**
```json
{
  "prediction_label": "walking",
  "confidence": 0.95,
  "csi_data_array": [100, 102, 105, ...],
  "pose_keypoints": [[x1, y1, z1], [x2, y2, z2], ...],
  "timestamp": "2026-05-04T15:11:44Z"
}
```

---

## 📈 Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Accuracy** | Activity classification accuracy | > 90% |
| **MPJPE** | Mean Per Joint Position Error (mm) | < 50 |
| **PA-MPJPE** | Procrustes-Aligned MPJPE (mm) | < 40 |
| **PCK@50** | % joints within 50mm | > 85% |
| **Latency** | Real-time inference latency (ms) | < 100 |

---

## 🎓 Learning Resources

### Getting Started
1. **Quick Start**: Follow the 5-minute setup above
2. **Verification**: Run `python verify_setup.py`
3. **Dashboard**: Open http://localhost:3000

### Understanding the Code
1. **Data Pipeline**: `ml/data/preprocessing.py`
2. **Model**: `ml/models/wifi_densepose.py`
3. **Training**: `ml/training/trainer.py`
4. **API**: `app/api/main.py`
5. **Frontend**: `frontend/src/App.tsx`

### Advanced Topics
1. Model architecture (BiLSTM + Attention)
2. Butterworth signal filtering
3. WebSocket real-time streaming
4. PyTorch training best practices
5. React hooks and WebSocket integration

---

## 🤝 Contributing

### Code Style
- Python: Black formatter, type hints
- React: ESLint, Prettier
- Configuration: YAML, JSON

### Testing
```powershell
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=ml --cov=app
```

### Debugging
- Set `WIFI_DEBUG=true` in `.env`
- Check logs in terminal output
- Use browser DevTools for frontend
- Use `pdb` for Python debugging

---

## 📝 File Summary

### Key Files (65+ total)

**ML Pipeline** (30+ files)
- `ml/models/wifi_densepose.py` - Main model
- `ml/training/trainer.py` - Training loop
- `ml/data/preprocessing.py` - Signal processing

**API Backend** (13 files)
- `app/api/main.py` - FastAPI server
- `app/api/routes/websocket.py` - WebSocket
- `app/services/csi_reader.py` - Serial reader

**Frontend** (12 files)
- `frontend/src/App.tsx` - Main app
- `frontend/src/components/ActivityDashboard.tsx` - UI
- `frontend/src/hooks/useWebSocket.ts` - WebSocket hook

**Tools & Config** (10+ files)
- `run.ps1`, `run.bat` - Command wrappers
- `requirements.txt` - Dependencies
- `verify_setup.py` - Verification script

---

## ✅ Verification Checklist

Before using:
- [ ] Python 3.10+ installed
- [ ] Repository in `D:\Project\WifiDensePose`
- [ ] `verify_setup.py` passes all checks
- [ ] Dependencies installed with `.\run.ps1 install`
- [ ] API starts on port 8000
- [ ] Frontend starts on port 3000
- [ ] Dashboard loads at http://localhost:3000

---

## 📞 Support & Help

| Issue | Solution |
|-------|----------|
| **Installation error** | Run `python verify_setup.py` |
| **Port in use** | Change port in `app/core/config.py` |
| **Module not found** | Run `.\run.ps1 install` |
| **API not starting** | Check `netstat -ano \| findstr :8000` |
| **WebSocket failed** | Verify `.env` and check browser console |
| **ESP32 not detected** | Check COM port in Device Manager |
| **Tests failing** | Run with `pytest tests/ -v` |

---

## 🎉 Summary

You now have a **complete WiFi-based activity recognition system**:

✅ ML pipeline (data → inference)  
✅ Real-time API backend  
✅ Interactive React dashboard  
✅ WebSocket streaming  
✅ Windows PowerShell support  
✅ Comprehensive documentation  
✅ Unit test framework  
✅ Data collection tools  

### Get Started Now

```powershell
cd D:\Project\WifiDensePose
python verify_setup.py
.\run.ps1 install
.\run.ps1 api       # Terminal 1
.\run.ps1 frontend  # Terminal 2
# Open: http://localhost:3000
```

---

## 📄 License

MIT License

---

**Version**: 1.0  
**Status**: ✅ Ready to Use  
**Last Updated**: May 4, 2026  
**Platform**: Windows (PowerShell)
