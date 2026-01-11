"""
Simple Dataset for TransNetR Dynamic Head Training

Uses numpy and cv2 only (no imgaug) for guaranteed consistent output sizes.
Handles 3000x3000 images with random 512x512 patch extraction.
"""

import os
import numpy as np
import torch
from torch.utils import data
import cv2
import pandas as pd
import scipy.ndimage


class TransNetRDataset(data.Dataset):
    """
    Training Dataset for TransNetR with Dynamic Head.
    
    Extracts 512x512 random patches from 3000x3000 images.
    Uses simple cv2/numpy augmentations for consistent output.
    
    CSV columns required:
        - image_path: Path to image
        - label_path: Path to mask
        - name: Sample name
        - task_id: Task ID (0-5)
        - scale_id: Scale ID (0-3)
    """
    
    def __init__(self, csv_path, crop_size=512, is_train=True, edge_weight=1.0):
        """
        Args:
            csv_path: Path to CSV file with data info
            crop_size: Output patch size (int or tuple). Default 512
            is_train: Whether to apply augmentations
            edge_weight: Weight for edge pixels
        """
        self.df = pd.read_csv(csv_path)
        # Handle both tuple (H, W) and int inputs
        if isinstance(crop_size, tuple):
            self.crop_size = crop_size[0]  # Use height as crop size (assumes square)
        else:
            self.crop_size = crop_size
        self.is_train = is_train
        self.edge_weight = edge_weight
        
        print(f'{len(self.df)} images are loaded from {csv_path}!')

    def __len__(self):
        return len(self.df)

    def _load_image(self, path):
        """Load image as float32 in range 0-1"""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(np.float32) / 255.0

    def _load_mask(self, path):
        """Load mask as binary float32"""
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not load mask: {path}")
        mask = mask.astype(np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)
        return mask

    def _random_crop(self, image, mask, size):
        """Extract random crop of given size (single crop, used as helper)"""
        h, w = image.shape[:2]
        
        if h < size or w < size:
            # Pad if too small
            pad_h = max(0, size - h)
            pad_w = max(0, size - w)
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='reflect')
            h, w = image.shape[:2]
        
        # Random top-left corner
        top = np.random.randint(0, h - size + 1)
        left = np.random.randint(0, w - size + 1)
        
        image_crop = image[top:top+size, left:left+size]
        mask_crop = mask[top:top+size, left:left+size]
        
        return image_crop, mask_crop

    def _random_crop_hats(self, image, mask, size, max_fg_ratio=0.8, max_attempts=50):
        """
        HATs-style random crop with foreground filtering.
        
        Rejects patches where foreground > max_fg_ratio to avoid
        over-saturated regions and ensure diverse sampling.
        
        Args:
            image: Input image (H, W, C)
            mask: Binary mask (H, W)
            size: Crop size (int)
            max_fg_ratio: Maximum allowed foreground ratio (default 0.8)
            max_attempts: Maximum crop attempts (default 50)
        
        Returns:
            image_crop, mask_crop
        """
        h, w = image.shape[:2]
        
        # Pad if needed
        if h < size or w < size:
            pad_h = max(0, size - h)
            pad_w = max(0, size - w)
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='reflect')
            h, w = image.shape[:2]
        
        # If image is exactly crop size, just return it
        if h == size and w == size:
            return image, mask
        
        # HATs strategy: reject patches with >80% foreground
        max_fg_pixels = max_fg_ratio * size * size
        
        for _ in range(max_attempts):
            # Random top-left corner
            top = np.random.randint(0, h - size + 1)
            left = np.random.randint(0, w - size + 1)
            
            mask_crop = mask[top:top+size, left:left+size]
            fg_pixels = mask_crop.sum()
            
            # Accept if foreground is not too dominant
            if fg_pixels <= max_fg_pixels:
                image_crop = image[top:top+size, left:left+size]
                return image_crop, mask_crop
        
        # Fallback: return last crop
        image_crop = image[top:top+size, left:left+size]
        return image_crop, mask_crop

    def _augment(self, image, mask):
        """Apply simple augmentations (training only)"""
        # Horizontal flip (50%)
        if np.random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()
        
        # Vertical flip (50%)
        if np.random.random() > 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()
        
        # Random 90-degree rotation
        k = np.random.randint(0, 4)
        image = np.rot90(image, k).copy()
        mask = np.rot90(mask, k).copy()
        
        # Brightness/contrast adjustment (image only)
        if np.random.random() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)  # Contrast
            beta = np.random.uniform(-0.1, 0.1)  # Brightness
            image = np.clip(alpha * image + beta, 0, 1)
        
        # Gaussian noise (image only)
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 0.02, image.shape)
            image = np.clip(image + noise, 0, 1).astype(np.float32)
        
        return image, mask

    def __getitem__(self, index):
        row = self.df.iloc[index]
        
        # Load data
        image = self._load_image(row["image_path"])
        mask = self._load_mask(row["label_path"])
        name = row["name"]
        task_id = int(row["task_id"])
        scale_id = int(row["scale_id"])
        
        # Extract random 512x512 patch using HATs strategy
        # HATs rejects patches with >80% foreground to avoid over-saturated regions
        image, mask = self._random_crop_hats(image, mask, self.crop_size)
        
        # Apply augmentations (training only)
        if self.is_train:
            image, mask = self._augment(image, mask)
        
        # Robust size enforcement - handle any edge cases
        target_h, target_w = self.crop_size, self.crop_size
        
        # Check if resize is needed (handles edge cases like (0, 512))
        if image.shape[0] != target_h or image.shape[1] != target_w or \
           image.shape[0] == 0 or image.shape[1] == 0:
            try:
                image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            except Exception:
                # Fallback: create a blank image
                image = np.zeros((target_h, target_w, 3), dtype=np.float32)
        
        if mask.shape[0] != target_h or mask.shape[1] != target_w or \
           mask.shape[0] == 0 or mask.shape[1] == 0:
            try:
                mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            except Exception:
                # Fallback: create blank mask
                mask = np.zeros((target_h, target_w), dtype=np.float32)
        
        # Re-binarize mask after any resize
        mask = (mask > 0.5).astype(np.float32)
        
        # Convert to channels-first: (H, W, C) -> (C, H, W)
        image = image.transpose((2, 0, 1)).astype(np.float32)
        mask = mask.astype(np.float32)
        
        # Compute edge weight
        if self.edge_weight > 0:
            mask_bool = mask.astype(bool)  # Convert to boolean for bitwise ops
            weight = scipy.ndimage.binary_dilation(mask_bool, iterations=2) & ~mask_bool
            weight = weight.astype(np.float32)
        else:
            weight = np.ones_like(mask, dtype=np.float32)
        
        # Final shape verification (should not fail now)
        if image.shape != (3, self.crop_size, self.crop_size):
            raise ValueError(f"Image shape mismatch: {image.shape}")
        if mask.shape != (self.crop_size, self.crop_size):
            raise ValueError(f"Mask shape mismatch: {mask.shape}")
        
        return {
            'image': image,
            'label': mask,
            'weight': weight,
            'name': name,
            'task_id': task_id,
            'scale_id': scale_id
        }


class TransNetRValDataset(data.Dataset):
    """
    Validation Dataset for TransNetR with Dynamic Head.
    
    Center crops to target size for consistent evaluation.
    No augmentation.
    """
    
    def __init__(self, csv_path, target_size=512):
        self.df = pd.read_csv(csv_path)
        # Handle both tuple (H, W) and int inputs
        if isinstance(target_size, tuple):
            self.target_size = target_size[0]  # Use height as target size (assumes square)
        else:
            self.target_size = target_size
        print(f'{len(self.df)} validation images are loaded!')

    def __len__(self):
        return len(self.df)

    def _load_image(self, path):
        """Load image as float32 in range 0-1"""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(np.float32) / 255.0

    def _load_mask(self, path):
        """Load mask as binary float32"""
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not load mask: {path}")
        mask = mask.astype(np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)
        return mask

    def _center_crop_or_pad(self, image, mask, size):
        """Center crop if larger, or pad if smaller"""
        h, w = image.shape[:2]
        
        # Pad if too small
        if h < size or w < size:
            pad_h = max(0, size - h)
            pad_w = max(0, size - w)
            top_pad = pad_h // 2
            left_pad = pad_w // 2
            image = np.pad(image, ((top_pad, pad_h - top_pad), (left_pad, pad_w - left_pad), (0, 0)), mode='reflect')
            mask = np.pad(mask, ((top_pad, pad_h - top_pad), (left_pad, pad_w - left_pad)), mode='reflect')
            h, w = image.shape[:2]
        
        # Center crop if larger
        if h > size or w > size:
            top = (h - size) // 2
            left = (w - size) // 2
            image = image[top:top+size, left:left+size]
            mask = mask[top:top+size, left:left+size]
        
        return image, mask

    def __getitem__(self, index):
        row = self.df.iloc[index]
        
        # Load data
        image = self._load_image(row["image_path"])
        mask = self._load_mask(row["label_path"])
        name = row["name"]
        task_id = int(row["task_id"])
        scale_id = int(row["scale_id"])
        
        # Center crop or pad to target size
        image, mask = self._center_crop_or_pad(image, mask, self.target_size)
        
        # Ensure exact size
        if image.shape[0] != self.target_size or image.shape[1] != self.target_size:
            image = cv2.resize(image, (self.target_size, self.target_size))
            mask = cv2.resize(mask, (self.target_size, self.target_size))
        
        # Binarize mask
        mask = (mask > 0.5).astype(np.float32)
        
        # Convert to channels-first
        image = image.transpose((2, 0, 1)).astype(np.float32)
        mask = mask.astype(np.float32)
        weight = np.ones_like(mask, dtype=np.float32)
        
        # Final shape verification
        assert image.shape == (3, self.target_size, self.target_size), f"Image shape {image.shape}"
        assert mask.shape == (self.target_size, self.target_size), f"Mask shape {mask.shape}"
        
        return {
            'image': image,
            'label': mask,
            'weight': weight,
            'name': name,
            'task_id': task_id,
            'scale_id': scale_id
        }


def collate_fn(batch):
    """Custom collate function to handle dictionary outputs."""
    images = torch.from_numpy(np.stack([item['image'] for item in batch], axis=0))
    labels = torch.from_numpy(np.stack([item['label'] for item in batch], axis=0))
    weights = torch.from_numpy(np.stack([item['weight'] for item in batch], axis=0))
    names = [item['name'] for item in batch]
    task_ids = torch.tensor([item['task_id'] for item in batch], dtype=torch.long)
    scale_ids = torch.tensor([item['scale_id'] for item in batch], dtype=torch.long)
    
    return {
        'image': images,
        'label': labels,
        'weight': weights,
        'name': names,
        'task_id': task_ids,
        'scale_id': scale_ids
    }


if __name__ == '__main__':
    # Test dataset
    csv_path = 'data/train_data_list.csv'
    
    if os.path.exists(csv_path):
        dataset = TransNetRDataset(csv_path)
        print(f"Dataset length: {len(dataset)}")
        
        sample = dataset[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Label shape: {sample['label'].shape}")
        print(f"Task ID: {sample['task_id']}")
        print(f"Scale ID: {sample['scale_id']}")
    else:
        print(f"CSV file not found: {csv_path}")
