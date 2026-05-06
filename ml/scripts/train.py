#!/usr/bin/env python
"""
Training Script for WiFiDensePose

Usage:
    python -m ml.scripts.train --config ml/configs/base.yaml --data path/to/data
"""

import argparse
import yaml
from pathlib import Path
import sys

import torch
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml.models import WiFiDensePoseNet
from ml.data import CSIPoseDataset, create_data_loaders
from ml.training import Trainer


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Train WiFiDensePose model')
    
    parser.add_argument('--config', '-c', type=str, default='ml/configs/base.yaml',
                        help='Path to config YAML file')
    parser.add_argument('--csi-data', type=str, required=True,
                        help='Path to CSI data CSV')
    parser.add_argument('--pose-data', type=str, required=True,
                        help='Path to pose annotations CSV')
    parser.add_argument('--output', '-o', type=str, default='outputs',
                        help='Output directory for checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Set seeds
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create dataset
    dataset = CSIPoseDataset(
        csi_path=args.csi_data,
        pose_path=args.pose_data,
        window_size=config['data']['time_steps'],
        stride=config['data']['window_stride']
    )
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset,
        batch_size=config['training']['batch_size'],
        train_split=config['splits']['train'],
        val_split=config['splits']['val'],
        seed=seed
    )
    
    print(f"Train: {len(train_loader.dataset)} samples")
    print(f"Val: {len(val_loader.dataset)} samples")
    print(f"Test: {len(test_loader.dataset)} samples")
    
    # Create model
    model = WiFiDensePoseNet(
        num_subcarriers=config['data']['num_subcarriers'],
        time_steps=config['data']['time_steps'],
        num_joints=config['model']['num_joints'],
        spatial_channels=config['model']['spatial_channels'],
        hidden_dim=config['model']['hidden_dim'],
        num_heads=config['model']['num_heads'],
        dropout=config['model']['dropout']
    )
    
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Create trainer
    trainer_config = {
        **config['training'],
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_config
    )
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume}")
    
    # Train
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    history = trainer.train(
        num_epochs=config['training']['epochs'],
        save_dir=str(output_dir)
    )
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    # Would add test evaluation here
    
    print(f"\nTraining complete! Outputs saved to {output_dir}")


if __name__ == '__main__':
    main()
