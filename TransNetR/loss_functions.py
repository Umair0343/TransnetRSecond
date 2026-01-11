"""
Loss Functions for TransNetR Dynamic Head Training

Based on HATs loss functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    """
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target, weight=None):
        """
        Args:
            pred: Predictions (B, 2, H, W) - logits or softmax
            target: Ground truth (B, H, W) - binary mask
            weight: Edge weights (B, H, W)
        """
        # Apply softmax if logits
        if pred.shape[1] == 2:
            pred = F.softmax(pred, dim=1)[:, 1, :, :]  # Take foreground channel
        
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        if weight is not None:
            weight = weight.contiguous().view(-1)
            intersection = (pred * target * weight).sum()
            dice = (2. * intersection + self.smooth) / (
                (pred * weight).sum() + (target * weight).sum() + self.smooth
            )
        else:
            intersection = (pred * target).sum()
            dice = (2. * intersection + self.smooth) / (
                pred.sum() + target.sum() + self.smooth
            )
        
        return 1 - dice


class BCELoss(nn.Module):
    """
    Binary Cross Entropy Loss with optional edge weighting.
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, pred, target, weight=None):
        """
        Args:
            pred: Predictions (B, 2, H, W) - logits
            target: Ground truth (B, H, W) - binary mask
            weight: Edge weights (B, H, W)
        """
        # Take foreground logits
        if pred.shape[1] == 2:
            pred = pred[:, 1, :, :]  # Foreground channel
        
        loss = self.bce(pred, target)
        
        if weight is not None:
            loss = loss * (1 + weight)  # Increase weight on edges
        
        return loss.mean()


class DiceBCELoss(nn.Module):
    """
    Combined Dice and BCE Loss.
    """
    def __init__(self, dice_weight=1.0, bce_weight=1.0):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.bce_loss = BCELoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, pred, target, weight=None):
        dice = self.dice_loss(pred, target, weight)
        bce = self.bce_loss(pred, target, weight)
        return self.dice_weight * dice + self.bce_weight * bce


class DiceLoss4MOTS(nn.Module):
    """
    Dice Loss for Multi-Organ/Task Segmentation (from HATs).
    Uses one-hot encoded targets.
    """
    def __init__(self, num_classes=2, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target, weight=None):
        """
        Args:
            pred: Predictions (B, num_classes, H, W) - logits
            target: Ground truth (B, num_classes, H, W) - one-hot encoded
            weight: Edge weights (B, H, W)
        """
        pred = F.softmax(pred, dim=1)
        
        # Focus on foreground class
        pred_fg = pred[:, 1, :, :].contiguous().view(-1)
        target_fg = target[:, 1, :, :].contiguous().view(-1)
        
        if weight is not None:
            weight = weight.contiguous().view(-1)
            intersection = (pred_fg * target_fg * weight).sum()
            dice = (2. * intersection + self.smooth) / (
                (pred_fg * weight).sum() + (target_fg * weight).sum() + self.smooth
            )
        else:
            intersection = (pred_fg * target_fg).sum()
            dice = (2. * intersection + self.smooth) / (
                pred_fg.sum() + target_fg.sum() + self.smooth
            )
        
        return 1 - dice


class CELoss4MOTS(nn.Module):
    """
    Cross Entropy Loss for Multi-Organ/Task Segmentation (from HATs).
    """
    def __init__(self, weight=None, num_classes=2, ignore_index=255):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        if weight is not None:
            self.register_buffer('weight', torch.FloatTensor(weight))
        else:
            self.weight = None
        # Note: CE loss created in forward to use correct device

    def forward(self, pred, target, edge_weight=None):
        """
        Args:
            pred: Predictions (B, num_classes, H, W) - logits
            target: Ground truth (B, num_classes, H, W) - one-hot encoded
            edge_weight: Edge weights (B, H, W)
        """
        # Convert one-hot back to class indices
        target_indices = target.argmax(dim=1)  # (B, H, W)
        
        # Create CE loss (weight is a buffer, so it's on correct device)
        loss = F.cross_entropy(pred, target_indices, weight=self.weight, 
                              ignore_index=self.ignore_index, reduction='none')
        
        if edge_weight is not None:
            loss = loss * (1 + edge_weight)
        
        return loss.mean()


class FocalLoss4MOTS(nn.Module):
    """
    Focal Loss for Multi-Organ/Task Segmentation.
    
    Focal Loss down-weights well-classified examples and focuses on hard ones.
    This helps with both:
    1. Class imbalance (background vs foreground)
    2. Hard examples that are difficult to segment
    
    Formula: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """
    def __init__(self, alpha=0.25, gamma=2.0, num_classes=2):
        """
        Args:
            alpha: Weighting factor for foreground class (default 0.25).
                   Set higher (e.g., 0.75) to focus more on foreground.
            gamma: Focusing parameter. Higher values = more focus on hard examples.
                   Default 2.0. Use 0 for standard cross-entropy.
            num_classes: Number of classes (default 2 for binary segmentation)
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, pred, target, edge_weight=None):
        """
        Args:
            pred: Predictions (B, num_classes, H, W) - logits
            target: Ground truth (B, num_classes, H, W) - one-hot encoded
            edge_weight: Edge weights (B, H, W)
        """
        # Apply softmax to get probabilities
        probs = F.softmax(pred, dim=1)
        
        # Get foreground probability and target
        p = probs[:, 1, :, :]  # Foreground probability (B, H, W)
        t = target[:, 1, :, :]  # Foreground target (B, H, W)
        
        # Calculate p_t (probability of correct class)
        p_t = p * t + (1 - p) * (1 - t)
        
        # Calculate alpha_t (class weighting)
        alpha_t = self.alpha * t + (1 - self.alpha) * (1 - t)
        
        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma
        
        # Cross-entropy term: -log(p_t)
        ce = -torch.log(p_t + 1e-8)
        
        # Focal loss
        focal_loss = alpha_t * focal_weight * ce
        
        # Apply edge weight if provided
        if edge_weight is not None:
            focal_loss = focal_loss * (1 + edge_weight)
        
        return focal_loss.mean()


class DiceFocalLoss4MOTS(nn.Module):
    """
    Combined Dice + Focal Loss for better segmentation.
    
    Dice Loss handles global overlap while Focal Loss helps with hard examples
    and class imbalance at the pixel level.
    """
    def __init__(self, dice_weight=1.0, focal_weight=1.0, alpha=0.25, gamma=2.0):
        """
        Args:
            dice_weight: Weight for dice loss (default 1.0)
            focal_weight: Weight for focal loss (default 1.0)
            alpha: Focal loss alpha parameter
            gamma: Focal loss gamma parameter
        """
        super().__init__()
        self.dice_loss = DiceLoss4MOTS()
        self.focal_loss = FocalLoss4MOTS(alpha=alpha, gamma=gamma)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, pred, target, edge_weight=None):
        dice = self.dice_loss(pred, target, edge_weight)
        focal = self.focal_loss(pred, target, edge_weight)
        return self.dice_weight * dice + self.focal_weight * focal


def one_hot_encode(target, num_classes=2):
    """
    Convert binary mask to one-hot encoded tensor.
    
    Args:
        target: Binary mask (B, H, W) with values 0 or 1
        num_classes: Number of classes (default 2 for binary)
    
    Returns:
        One-hot tensor (B, num_classes, H, W)
    """
    target = target.long()
    target_extend = target.unsqueeze(1)  # (B, 1, H, W)
    one_hot = torch.zeros(target.size(0), num_classes, target.size(1), target.size(2),
                         device=target.device)
    one_hot.scatter_(1, target_extend, 1)
    return one_hot


def dice_score(pred, target, smooth=1e-5):
    """
    Calculate Dice score for evaluation.
    
    Args:
        pred: Predictions (B, 2, H, W) or (B, H, W)
        target: Ground truth (B, H, W)
    
    Returns:
        Dice score (scalar)
    """
    if pred.dim() == 4 and pred.shape[1] == 2:
        pred = F.softmax(pred, dim=1)[:, 1, :, :]  # Foreground probability
    
    pred_binary = (pred > 0.5).float()
    
    pred = pred_binary.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice.item()


if __name__ == '__main__':
    # Test loss functions
    batch_size = 4
    H, W = 256, 256
    
    # Dummy data
    pred = torch.randn(batch_size, 2, H, W)
    target = torch.randint(0, 2, (batch_size, H, W)).float()
    weight = torch.ones(batch_size, H, W)
    
    # Test losses
    dice_loss = DiceLoss()
    bce_loss = BCELoss()
    dice_bce_loss = DiceBCELoss()
    
    print(f"Dice Loss: {dice_loss(pred, target, weight):.4f}")
    print(f"BCE Loss: {bce_loss(pred, target, weight):.4f}")
    print(f"Dice+BCE Loss: {dice_bce_loss(pred, target, weight):.4f}")
    
    # Test one-hot encoding
    target_onehot = one_hot_encode(target.long())
    print(f"One-hot shape: {target_onehot.shape}")
    
    # Test MOTS losses
    dice_mots = DiceLoss4MOTS()
    ce_mots = CELoss4MOTS()
    
    print(f"Dice4MOTS Loss: {dice_mots(pred, target_onehot, weight):.4f}")
    print(f"CE4MOTS Loss: {ce_mots(pred, target_onehot, weight):.4f}")
    
    # Test dice score
    print(f"Dice Score: {dice_score(pred, target):.4f}")
    
    print("\nAll loss functions working correctly!")
