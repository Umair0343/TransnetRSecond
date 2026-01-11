"""
Training Script for TransNetR with Dynamic Head

Features:
- HATs-style ImagePool for homogeneous batching per task
- Dynamic head with task/scale conditioning
- Dice + BCE loss
- Validation with per-task metrics
"""

import os
import sys
import time
import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tensorboardX import SummaryWriter

from model_dynamic import TransNetR_DynamicHead
from dataset import TransNetRDataset, TransNetRValDataset, collate_fn
from loss_functions import DiceLoss4MOTS, CELoss4MOTS, FocalLoss4MOTS, one_hot_encode, dice_score


class ImagePool:
    """
    Image pool for homogeneous batching (from HATs/Omni-Seg).
    Accumulates samples of the same task until batch is full.
    """
    def __init__(self, pool_size=8):
        self.pool_size = pool_size
        self.images = []
        self.masks = []
        self.weights = []
        self.scale_ids = []

    def add(self, image, mask, weight, scale_id):
        self.images.append(image)
        self.masks.append(mask)
        self.weights.append(weight)
        self.scale_ids.append(scale_id)

    def is_full(self):
        return len(self.images) >= self.pool_size

    def get_batch(self):
        images = torch.stack(self.images[:self.pool_size], dim=0)
        masks = torch.stack(self.masks[:self.pool_size], dim=0)
        weights = torch.stack(self.weights[:self.pool_size], dim=0)
        scale_ids = torch.stack(self.scale_ids[:self.pool_size], dim=0)
        return images, masks, weights, scale_ids

    def clear(self):
        self.images = []
        self.masks = []
        self.weights = []
        self.scale_ids = []

    def __len__(self):
        return len(self.images)


def get_arguments():
    parser = argparse.ArgumentParser(description="TransNetR Dynamic Head Training")
    
    # Data paths
    parser.add_argument("--train_csv", type=str, required=True,
                       help="Path to training CSV file")
    parser.add_argument("--val_csv", type=str, required=True,
                       help="Path to validation CSV file")
    
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10,
                       help="Early stopping patience")
    
    # Model parameters
    parser.add_argument("--num_tasks", type=int, default=6)
    parser.add_argument("--num_scales", type=int, default=4)
    parser.add_argument("--input_size", type=int, default=512)
    
    # Output
    parser.add_argument("--output_dir", type=str, default="output",
                       help="Directory for checkpoints and logs")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    
    # Hardware
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    
    # Training strategy - ImagePool is REQUIRED for dynamic head
    parser.add_argument("--use_imagepool", action="store_true", default=True,
                       help="Use ImagePool for homogeneous batching (REQUIRED for dynamic head)")
    parser.add_argument("--no_imagepool", action="store_true",
                       help="Disable ImagePool (WARNING: may cause issues with dynamic head)")
    parser.add_argument("--pool_size", type=int, default=4,
                       help="Pool size for ImagePool")
    
    # Loss function options - Focal Loss is DEFAULT (helps with class imbalance)
    parser.add_argument("--no_focal_loss", action="store_true",
                       help="Disable Focal Loss and use standard CE Loss instead")
    parser.add_argument("--focal_alpha", type=float, default=0.75,
                       help="Focal loss alpha (foreground weight). Higher = more focus on foreground. Default 0.75")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                       help="Focal loss gamma (focusing parameter). Higher = more focus on hard examples. Default 2.0")
    
    return parser.parse_args()


def train_epoch(model, loader, optimizer, loss_dice, loss_ce, device, 
                use_imagepool=True, pool_size=4, num_tasks=6):
    """Train for one epoch."""
    model.train()
    
    epoch_loss = 0.0
    epoch_dice = 0.0
    num_batches = 0
    
    if use_imagepool:
        # Create pools for each task
        task_pools = {i: ImagePool(pool_size) for i in range(num_tasks)}
    
    for batch_idx, batch in enumerate(loader):
        images = batch['image'].to(device, dtype=torch.float32)
        labels = batch['label'].to(device, dtype=torch.float32)
        weights = batch['weight'].to(device, dtype=torch.float32)
        task_ids = batch['task_id'].to(device)
        scale_ids = batch['scale_id'].to(device)
        
        if use_imagepool:
            # Add to task pools
            for i in range(len(images)):
                tid = task_ids[i].item()
                task_pools[tid].add(
                    images[i], labels[i], weights[i], scale_ids[i]
                )
            
            # Process full pools
            for tid, pool in task_pools.items():
                if pool.is_full():
                    pool_images, pool_labels, pool_weights, pool_scales = pool.get_batch()
                    pool_task_ids = torch.full((pool_size,), tid, device=device)
                    
                    optimizer.zero_grad()
                    
                    # Forward pass
                    outputs = model(pool_images, pool_task_ids, pool_scales)
                    
                    # One-hot encode labels
                    labels_onehot = one_hot_encode(pool_labels.long(), num_classes=2)
                    
                    # Calculate loss
                    loss_d = loss_dice(outputs, labels_onehot, pool_weights)
                    loss_c = loss_ce(outputs, labels_onehot, pool_weights)
                    loss = loss_d + loss_c
                    
                    # Backward pass
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    epoch_dice += dice_score(outputs, pool_labels)
                    num_batches += 1
                    
                    pool.clear()
        else:
            # Standard training - WARNING: requires all samples to have same task_id!
            # Check if all task_ids are the same
            if not torch.all(task_ids == task_ids[0]):
                print(f"WARNING: Mixed task_ids in batch! Using task_id={task_ids[0].item()} for all.")
                print("Consider using --use_imagepool for proper training.")
            
            optimizer.zero_grad()
            
            # Forward pass (uses task_ids[0] for all samples)
            outputs = model(images, task_ids, scale_ids)
            
            # One-hot encode labels
            labels_onehot = one_hot_encode(labels.long(), num_classes=2)
            
            # Calculate loss
            loss_d = loss_dice(outputs, labels_onehot, weights)
            loss_c = loss_ce(outputs, labels_onehot, weights)
            loss = loss_d + loss_c
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_dice += dice_score(outputs, labels)
            num_batches += 1
    
    if num_batches > 0:
        epoch_loss /= num_batches
        epoch_dice /= num_batches
    
    return epoch_loss, epoch_dice


def validate_epoch(model, loader, loss_dice, loss_ce, device, num_tasks=6):
    """Validate for one epoch.
    
    Returns:
        epoch_loss: Average loss per batch
        sample_dice: Mean dice score across all samples (micro average)
        macro_dice: Mean dice score across tasks (macro average, treats all tasks equally)
        task_dice_avg: Dict mapping task_id to average dice for that task
    """
    model.eval()
    
    epoch_loss = 0.0
    epoch_dice = 0.0
    total_samples = 0  # FIX: Track total samples correctly
    task_dice = {i: [] for i in range(num_tasks)}
    num_batches = 0
    
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device, dtype=torch.float32)
            labels = batch['label'].to(device, dtype=torch.float32)
            weights = batch['weight'].to(device, dtype=torch.float32)
            task_ids = batch['task_id'].to(device)
            scale_ids = batch['scale_id'].to(device)
            
            # Forward pass
            outputs = model(images, task_ids, scale_ids)
            
            # One-hot encode labels
            labels_onehot = one_hot_encode(labels.long(), num_classes=2)
            
            # Calculate loss
            loss_d = loss_dice(outputs, labels_onehot, weights)
            loss_c = loss_ce(outputs, labels_onehot, weights)
            loss = loss_d + loss_c
            
            epoch_loss += loss.item()
            
            # Calculate dice per sample for task-wise metrics
            batch_size = len(images)
            for i in range(batch_size):
                d = dice_score(outputs[i:i+1], labels[i:i+1])
                epoch_dice += d
                tid = task_ids[i].item()
                task_dice[tid].append(d)
            
            total_samples += batch_size  # FIX: Accumulate actual sample count
            num_batches += 1
    
    # FIX: Proper averaging
    if num_batches > 0:
        epoch_loss /= num_batches
    
    sample_dice = 0.0
    if total_samples > 0:
        sample_dice = epoch_dice / total_samples  # FIX: Use total samples, not last batch
    
    # Calculate per-task dice (macro averaging)
    task_dice_avg = {}
    for tid, dices in task_dice.items():
        if dices:
            task_dice_avg[tid] = np.mean(dices)
        else:
            task_dice_avg[tid] = 0.0  # Handle tasks with no samples
    
    # Calculate macro dice (average across tasks - treats all tasks equally)
    macro_dice = np.mean(list(task_dice_avg.values())) if task_dice_avg else 0.0
    
    return epoch_loss, sample_dice, macro_dice, task_dice_avg


def main():
    args = get_arguments()
    
    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, 'train_log.txt')
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # TensorBoard
    writer = SummaryWriter(os.path.join(args.output_dir, 'runs'))
    
    # Log start time
    with open(log_path, 'a') as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"Training started: {datetime.datetime.now()}\n")
        f.write(f"Args: {vars(args)}\n")
        f.write(f"{'='*60}\n")
    
    # Create datasets
    train_dataset = TransNetRDataset(
        csv_path=args.train_csv,
        crop_size=(args.input_size, args.input_size),
        is_train=True
    )
    
    val_dataset = TransNetRValDataset(
        csv_path=args.val_csv,
        target_size=(args.input_size, args.input_size)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create model
    model = TransNetR_DynamicHead(
        num_tasks=args.num_tasks,
        num_scales=args.num_scales
    )
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer and scheduler
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5, verbose=True)
    
    # Loss functions - Focal Loss is DEFAULT
    loss_dice = DiceLoss4MOTS(num_classes=2).to(device)
    if args.no_focal_loss:
        print("Using standard CE Loss")
        loss_ce = CELoss4MOTS(weight=[1., 1.], num_classes=2).to(device)
    else:
        print(f"Using Focal Loss with alpha={args.focal_alpha}, gamma={args.focal_gamma}")
        loss_ce = FocalLoss4MOTS(alpha=args.focal_alpha, gamma=args.focal_gamma, num_classes=2).to(device)
    
    # Resume from checkpoint
    start_epoch = 0
    best_dice = 0.0
    
    if args.resume and os.path.exists(args.resume):
        print(f"Loading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_dice = checkpoint.get('best_dice', 0.0)
        print(f"Resumed from epoch {start_epoch}, best dice: {best_dice:.4f}")
    
    # Training loop
    no_improve_count = 0
    
    for epoch in range(start_epoch, args.num_epochs):
        start_time = time.time()
        
        # Train (use ImagePool unless explicitly disabled)
        use_pool = args.use_imagepool and not args.no_imagepool
        train_loss, train_dice = train_epoch(
            model, train_loader, optimizer, loss_dice, loss_ce, device,
            use_imagepool=use_pool,
            pool_size=args.pool_size,
            num_tasks=args.num_tasks
        )
        
        # Validate - now returns sample_dice, macro_dice, and per-task dice
        val_loss, sample_dice, macro_dice, task_dice = validate_epoch(
            model, val_loader, loss_dice, loss_ce, device,
            num_tasks=args.num_tasks
        )
        
        # Update scheduler based on macro dice (treats all tasks equally)
        scheduler.step(macro_dice)
        
        # Time
        epoch_time = time.time() - start_time
        
        # Log with clear metric names
        log_str = f"Epoch {epoch+1}/{args.num_epochs} ({epoch_time:.1f}s)\n"
        log_str += f"  Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}\n"
        log_str += f"  Val Loss: {val_loss:.4f}\n"
        log_str += f"  Val Dice (sample-level): {sample_dice:.4f}\n"
        log_str += f"  Val Dice (macro/task-level): {macro_dice:.4f}\n"
        log_str += f"  Per-Task Dice:\n"
        for tid in sorted(task_dice.keys()):
            log_str += f"    Task {tid}: {task_dice[tid]:.4f}\n"
        
        print(log_str)
        with open(log_path, 'a') as f:
            f.write(log_str)
        
        # TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Dice/train', train_dice, epoch)
        writer.add_scalar('Dice/val_sample', sample_dice, epoch)
        writer.add_scalar('Dice/val_macro', macro_dice, epoch)
        for tid, d in task_dice.items():
            writer.add_scalar(f'Dice/task_{tid}', d, epoch)
        
        # Save best model based on MACRO DICE (treats all tasks equally)
        if macro_dice > best_dice:
            best_dice = macro_dice
            no_improve_count = 0
            
            checkpoint_path = os.path.join(args.output_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_dice': best_dice,
                'task_dice': task_dice,  # Also save per-task dice for reference
            }, checkpoint_path)
            
            print(f"  -> New best model saved! Macro Dice: {best_dice:.4f}")
        else:
            no_improve_count += 1
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_dice': best_dice,
            }, checkpoint_path)
        
        # Early stopping
        if no_improve_count >= args.patience:
            print(f"Early stopping after {args.patience} epochs without improvement")
            break
    
    # Final log
    final_str = f"\nTraining finished!\nBest validation Macro Dice: {best_dice:.4f}\n"
    print(final_str)
    with open(log_path, 'a') as f:
        f.write(final_str)
    
    writer.close()


if __name__ == '__main__':
    main()
