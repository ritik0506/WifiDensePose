"""
Training Loop and Trainer Class
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional, Callable
from datetime import datetime
import json

from .losses import WiFiDensePoseLoss
from .metrics import compute_mpjpe, compute_pck, compute_pa_mpjpe


class Trainer:
    """
    Training orchestrator for WiFiDensePose models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Device
        self.device = torch.device(
            config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.model = self.model.to(self.device)
        
        # Loss
        self.criterion = WiFiDensePoseLoss(
            keypoint_l1_weight=config.get('keypoint_l1_weight', 1.0),
            keypoint_l2_weight=config.get('keypoint_l2_weight', 0.5),
            bone_weight=config.get('bone_weight', 0.3),
            temporal_weight=config.get('temporal_weight', 0.2)
        )
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Scheduler
        self.scheduler = self._create_scheduler()
        
        # State
        self.epoch = 0
        self.best_mpjpe = float('inf')
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_mpjpe': [], 'val_mpjpe': [],
            'learning_rate': []
        }
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer from config."""
        opt_name = self.config.get('optimizer', 'AdamW')
        lr = self.config.get('learning_rate', 1e-4)
        wd = self.config.get('weight_decay', 1e-5)
        
        if opt_name == 'AdamW':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == 'Adam':
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == 'SGD':
            return optim.SGD(self.model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
        else:
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler."""
        sched_name = self.config.get('scheduler', 'cosine')
        epochs = self.config.get('epochs', 100)
        
        if sched_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        elif sched_name == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=10
            )
        elif sched_name == 'step':
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
        return None
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_mpjpe = 0.0
        num_batches = 0
        
        for batch in self.train_loader:
            csi, pose = batch
            csi = csi.to(self.device)
            pose = pose.to(self.device)
            
            # Forward
            self.optimizer.zero_grad()
            pred = self.model(csi)
            
            # Loss
            target = {'keypoints_3d': pose}
            loss, loss_dict = self.criterion(pred, target)
            
            # Backward
            loss.backward()
            
            # Gradient clipping
            if self.config.get('grad_clip'):
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config['grad_clip']
                )
            
            self.optimizer.step()
            
            # Metrics
            with torch.no_grad():
                mpjpe = compute_mpjpe(pred['keypoints_3d'], pose)
            
            total_loss += loss.item()
            total_mpjpe += mpjpe
            num_batches += 1
        
        return {
            'loss': total_loss / num_batches,
            'mpjpe': total_mpjpe / num_batches
        }
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        
        total_loss = 0.0
        total_mpjpe = 0.0
        total_pck = 0.0
        num_batches = 0
        
        for batch in self.val_loader:
            csi, pose = batch
            csi = csi.to(self.device)
            pose = pose.to(self.device)
            
            pred = self.model(csi)
            
            target = {'keypoints_3d': pose}
            loss, _ = self.criterion(pred, target)
            
            mpjpe = compute_mpjpe(pred['keypoints_3d'], pose)
            pck = compute_pck(pred['keypoints_3d'], pose, threshold=50.0)
            
            total_loss += loss.item()
            total_mpjpe += mpjpe
            total_pck += pck
            num_batches += 1
        
        return {
            'loss': total_loss / num_batches,
            'mpjpe': total_mpjpe / num_batches,
            'pck50': total_pck / num_batches
        }
    
    def train(
        self,
        num_epochs: int = None,
        save_dir: str = '.',
        callbacks: list = None
    ) -> Dict:
        """
        Full training loop.
        
        Args:
            num_epochs: Number of epochs (defaults to config)
            save_dir: Directory for checkpoints
            callbacks: Optional list of callback functions
        """
        num_epochs = num_epochs or self.config.get('epochs', 100)
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Training on {self.device}")
        print(f"Model params: {sum(p.numel() for p in self.model.parameters()):,}")
        print("-" * 60)
        
        for epoch in range(num_epochs):
            self.epoch = epoch + 1
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['mpjpe'])
                else:
                    self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_mpjpe'].append(train_metrics['mpjpe'])
            self.history['val_mpjpe'].append(val_metrics['mpjpe'])
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # Save best model
            if val_metrics['mpjpe'] < self.best_mpjpe:
                self.best_mpjpe = val_metrics['mpjpe']
                self.save_checkpoint(save_path / 'best_model.pth')
            
            # Print progress
            print(f"Epoch [{epoch+1:3d}/{num_epochs}] "
                  f"Train Loss: {train_metrics['loss']:.4f}, MPJPE: {train_metrics['mpjpe']:.2f} | "
                  f"Val Loss: {val_metrics['loss']:.4f}, MPJPE: {val_metrics['mpjpe']:.2f}, "
                  f"PCK@50: {val_metrics['pck50']:.1f}%")
            
            # Callbacks
            if callbacks:
                for cb in callbacks:
                    cb(self, train_metrics, val_metrics)
        
        # Save final model
        self.save_checkpoint(save_path / 'final_model.pth')
        
        # Save training history
        with open(save_path / 'history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print("-" * 60)
        print(f"Training complete. Best MPJPE: {self.best_mpjpe:.2f}")
        
        return self.history
    
    def save_checkpoint(self, path: str) -> None:
        """Save model checkpoint."""
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_mpjpe': self.best_mpjpe,
            'config': self.config
        }, path)
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_mpjpe = checkpoint['best_mpjpe']
