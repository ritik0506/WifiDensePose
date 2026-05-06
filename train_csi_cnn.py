"""
1D-CNN Training Script for WiFi CSI Activity Classification

Trains a lightweight convolutional neural network on CSI amplitude data
for deployment on microcontrollers or edge devices.
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib


# =============================================================================
# Configuration
# =============================================================================

RANDOM_SEED = 42
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_TRAIN_SPLIT = 0.8


# =============================================================================
# Dataset Class
# =============================================================================

class CSIDataset(Dataset):
    """PyTorch Dataset for CSI amplitude data."""
    
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray
    ):
        """
        Initialize CSI Dataset.
        
        Args:
            features: Normalized CSI amplitude array (samples x subcarriers)
            labels: Encoded label array (samples,)
        """
        # Convert to tensors
        # Shape: (samples, 1, subcarriers) for 1D convolution
        self.features = torch.tensor(
            features, dtype=torch.float32
        ).unsqueeze(1)  # Add channel dimension
        self.labels = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


# =============================================================================
# 1D-CNN Model Architecture
# =============================================================================

class LightweightCSICNN(nn.Module):
    """
    Lightweight 1D-CNN for CSI-based activity classification.
    
    Designed for edge deployment with minimal parameters while
    maintaining good accuracy on time-series classification.
    """
    
    def __init__(
        self,
        input_size: int,
        num_classes: int,
        channels: list = None
    ):
        """
        Initialize the CNN model.
        
        Args:
            input_size: Number of CSI subcarriers (input length)
            num_classes: Number of activity classes
            channels: List of channel sizes for conv layers
        """
        super(LightweightCSICNN, self).__init__()
        
        if channels is None:
            channels = [16, 32, 64]  # Lightweight default
        
        self.input_size = input_size
        self.num_classes = num_classes
        
        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, channels[0], kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(channels[0]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(channels[0], channels[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(channels[1]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(channels[1], channels[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(channels[2]),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # Global average pooling
        )
        
        # Fully connected classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[2], 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# Data Loading and Preprocessing
# =============================================================================

def load_csv_data(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load CSI data from CSV file.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Tuple of (features array, labels array)
    """
    print(f"[INFO] Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Extract labels
    if 'label' not in df.columns:
        raise ValueError("CSV must contain a 'label' column")
    
    labels = df['label'].values
    
    # Extract features (all columns except timestamp and label)
    feature_cols = [col for col in df.columns if col not in ['timestamp', 'label']]
    features = df[feature_cols].values
    
    print(f"[INFO] Loaded {len(features)} samples with {features.shape[1]} features")
    print(f"[INFO] Classes found: {np.unique(labels)}")
    
    return features, labels


def preprocess_data(
    features: np.ndarray,
    labels: np.ndarray,
    scaler: Optional[StandardScaler] = None,
    encoder: Optional[LabelEncoder] = None
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, LabelEncoder]:
    """
    Preprocess features and labels.
    
    Args:
        features: Raw feature array
        labels: Raw label array
        scaler: Existing scaler (for inference) or None to fit new
        encoder: Existing encoder (for inference) or None to fit new
        
    Returns:
        Tuple of (normalized features, encoded labels, scaler, encoder)
    """
    # Encode labels
    if encoder is None:
        encoder = LabelEncoder()
        encoded_labels = encoder.fit_transform(labels)
    else:
        encoded_labels = encoder.transform(labels)
    
    # Normalize features
    if scaler is None:
        scaler = StandardScaler()
        normalized_features = scaler.fit_transform(features)
    else:
        normalized_features = scaler.transform(features)
    
    print(f"[INFO] Label mapping: {dict(zip(encoder.classes_, range(len(encoder.classes_))))}")
    
    return normalized_features, encoded_labels, scaler, encoder


def create_data_loaders(
    features: np.ndarray,
    labels: np.ndarray,
    train_split: float = DEFAULT_TRAIN_SPLIT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    random_seed: int = RANDOM_SEED
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test DataLoaders.
    
    Args:
        features: Normalized feature array
        labels: Encoded label array
        train_split: Fraction of data for training
        batch_size: Batch size for DataLoader
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Create full dataset
    dataset = CSIDataset(features, labels)
    
    # Calculate split sizes
    train_size = int(len(dataset) * train_split)
    test_size = len(dataset) - train_size
    
    # Split dataset
    generator = torch.Generator().manual_seed(random_seed)
    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size], generator=generator
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"[INFO] Train samples: {train_size}, Test samples: {test_size}")
    
    return train_loader, test_loader


# =============================================================================
# Training Functions
# =============================================================================

def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    """
    Train for one epoch.
    
    Returns:
        Tuple of (average loss, accuracy)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for features, labels in train_loader:
        features = features.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item() * features.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """
    Evaluate model on test set.
    
    Returns:
        Tuple of (average loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            labels = labels.to(device)
            
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * features.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: torch.device = None
) -> dict:
    """
    Full training loop.
    
    Args:
        model: The CNN model
        train_loader: Training DataLoader
        test_loader: Test DataLoader
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        device: Torch device (CPU/CUDA)
        
    Returns:
        Training history dictionary
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }
    
    best_acc = 0.0
    best_model_state = None
    
    print(f"\n[INFO] Training on {device}")
    print(f"[INFO] Model parameters: {model.count_parameters():,}")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Evaluate
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )
        
        # Update scheduler
        scheduler.step(test_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        # Track best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_model_state = model.state_dict().copy()
        
        # Print progress
        print(f"Epoch [{epoch+1:3d}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
    
    print("-" * 60)
    print(f"[INFO] Best test accuracy: {best_acc:.2f}%")
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return history


# =============================================================================
# Model Export Functions
# =============================================================================

def save_model(
    model: nn.Module,
    scaler: StandardScaler,
    encoder: LabelEncoder,
    output_dir: str,
    model_name: str = 'csi_cnn'
) -> dict:
    """
    Save model weights, scaler, and encoder.
    
    Args:
        model: Trained model
        scaler: Fitted StandardScaler
        encoder: Fitted LabelEncoder
        output_dir: Output directory path
        model_name: Base name for saved files
        
    Returns:
        Dictionary of saved file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save model weights
    model_file = output_path / f'{model_name}.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_size': model.input_size,
        'num_classes': model.num_classes
    }, model_file)
    print(f"[OK] Model saved: {model_file}")
    
    # Save scaler
    scaler_file = output_path / f'{model_name}_scaler.joblib'
    joblib.dump(scaler, scaler_file)
    print(f"[OK] Scaler saved: {scaler_file}")
    
    # Save label encoder
    encoder_file = output_path / f'{model_name}_encoder.joblib'
    joblib.dump(encoder, encoder_file)
    print(f"[OK] Encoder saved: {encoder_file}")
    
    # Save model config as JSON
    config = {
        'input_size': model.input_size,
        'num_classes': model.num_classes,
        'class_names': encoder.classes_.tolist(),
        'total_parameters': model.count_parameters(),
        'created_at': datetime.now().isoformat()
    }
    config_file = output_path / f'{model_name}_config.json'
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"[OK] Config saved: {config_file}")
    
    return {
        'model': str(model_file),
        'scaler': str(scaler_file),
        'encoder': str(encoder_file),
        'config': str(config_file)
    }


def load_model(
    model_path: str,
    scaler_path: str,
    encoder_path: str,
    device: torch.device = None
) -> Tuple[nn.Module, StandardScaler, LabelEncoder]:
    """
    Load a trained model with its preprocessors.
    
    Args:
        model_path: Path to .pth model file
        scaler_path: Path to scaler joblib file
        encoder_path: Path to encoder joblib file
        device: Torch device
        
    Returns:
        Tuple of (model, scaler, encoder)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    model = LightweightCSICNN(
        input_size=checkpoint['input_size'],
        num_classes=checkpoint['num_classes']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Load preprocessors
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    
    return model, scaler, encoder


# =============================================================================
# Main Function
# =============================================================================

def main():
    """Command-line interface for training."""
    parser = argparse.ArgumentParser(
        description='Train 1D-CNN for CSI activity classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_csi_cnn.py --data csi_data.csv
  python train_csi_cnn.py --data csi_data.csv --epochs 100 --batch-size 64
  python train_csi_cnn.py --data csi_data.csv --output models/ --name my_model
        """
    )
    
    parser.add_argument('--data', '-d', type=str, required=True,
                        help='Path to CSV file with CSI data')
    parser.add_argument('--output', '-o', type=str, default='.',
                        help='Output directory for saved files (default: current dir)')
    parser.add_argument('--name', '-n', type=str, default='csi_cnn',
                        help='Model name prefix (default: csi_cnn)')
    parser.add_argument('--epochs', '-e', type=int, default=DEFAULT_EPOCHS,
                        help=f'Number of training epochs (default: {DEFAULT_EPOCHS})')
    parser.add_argument('--batch-size', '-b', type=int, default=DEFAULT_BATCH_SIZE,
                        help=f'Batch size (default: {DEFAULT_BATCH_SIZE})')
    parser.add_argument('--lr', type=float, default=DEFAULT_LEARNING_RATE,
                        help=f'Learning rate (default: {DEFAULT_LEARNING_RATE})')
    parser.add_argument('--train-split', type=float, default=DEFAULT_TRAIN_SPLIT,
                        help=f'Train/test split ratio (default: {DEFAULT_TRAIN_SPLIT})')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED,
                        help=f'Random seed (default: {RANDOM_SEED})')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Load data
    features, labels = load_csv_data(args.data)
    
    # Preprocess
    features, labels, scaler, encoder = preprocess_data(features, labels)
    
    # Create data loaders
    train_loader, test_loader = create_data_loaders(
        features, labels,
        train_split=args.train_split,
        batch_size=args.batch_size,
        random_seed=args.seed
    )
    
    # Initialize model
    input_size = features.shape[1]
    num_classes = len(encoder.classes_)
    model = LightweightCSICNN(input_size, num_classes)
    
    print(f"\n[INFO] Model Architecture:")
    print(model)
    
    # Train
    history = train_model(
        model,
        train_loader,
        test_loader,
        num_epochs=args.epochs,
        learning_rate=args.lr
    )
    
    # Save
    saved_files = save_model(
        model, scaler, encoder,
        output_dir=args.output,
        model_name=args.name
    )
    
    print(f"\n[OK] Training complete!")
    print(f"[OK] Files saved to: {args.output}")


if __name__ == '__main__':
    main()
