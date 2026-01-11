"""
Generate CSV data list from folder structure for TransNetR Dynamic Head training.

Expected folder structure:
├── train/
│   ├── 1_0_1_dt/           # task_id=0 (dt = distal tubule)
│   │   ├── HE/             # scale_id=0
│   │   │   ├── image1.png
│   │   │   └── mask1.png
│   │   ├── PAS/            # scale_id=1
│   │   ├── SIL/            # scale_id=2
│   │   └── TRI/            # scale_id=3
│   ├── 1_1_1_pt/           # task_id=1 (pt = proximal tubule)
│   ├── 1_2_0_cap/          # task_id=2 (cap = capsule)
│   ├── 1_3_0_tuft/         # task_id=3 (tuft)
│   ├── 1_4_1_art/          # task_id=4 (art = artery)
│   └── 1_5_3_ptc/          # task_id=5 (ptc = peritubular capillary)
└── val/
    └── ... (same structure)

Output CSV columns:
- image_path: Full path to image
- label_path: Full path to mask
- name: Sample identifier
- task_id: Task index (0-5)
- scale_id: Scale/stain index (0-3)
"""

import os
import glob
import argparse
import pandas as pd
from pathlib import Path


# Task mapping: folder name suffix -> task_id
TASK_MAPPING = {
    'dt': 0,      # distal tubule
    'pt': 1,      # proximal tubule
    'cap': 2,     # capsule
    'tuft': 3,    # tuft
    'art': 4,     # artery
    'ptc': 5,     # peritubular capillary
}

# Scale/Stain mapping: folder name -> scale_id
SCALE_MAPPING = {
    'HE': 0,
    'PAS': 1,
    'SIL': 2,
    'TRI': 3,
}

# Image extensions to look for
IMAGE_EXTENSIONS = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp']


def get_task_id_from_folder(folder_name):
    """
    Extract task_id from folder name like '1_0_1_dt' -> 'dt' -> 0
    """
    # Get the last part after underscore
    parts = folder_name.split('_')
    if len(parts) >= 4:
        task_suffix = parts[-1].lower()
        return TASK_MAPPING.get(task_suffix, -1)
    return -1


def get_scale_id_from_folder(folder_name):
    """
    Get scale_id from stain folder name like 'PAS' -> 1
    """
    return SCALE_MAPPING.get(folder_name.upper(), -1)


def find_mask_for_image(image_path, mask_patterns=None):
    """
    Find corresponding mask file for an image.
    
    Looks for:
    1. Same filename in 'masks' folder
    2. Filename with '_mask' suffix
    3. Filename with 'mask_' prefix
    """
    if mask_patterns is None:
        mask_patterns = ['mask', 'label', 'gt', 'seg']
    
    image_dir = os.path.dirname(image_path)
    image_name = os.path.basename(image_path)
    name_without_ext = os.path.splitext(image_name)[0]
    ext = os.path.splitext(image_name)[1]
    
    # Strategy 1: Check if there's a paired mask in same folder
    # (assuming images and masks have pattern like img001.png / img001_mask.png)
    for pattern in mask_patterns:
        mask_path = os.path.join(image_dir, f"{name_without_ext}_{pattern}{ext}")
        if os.path.exists(mask_path):
            return mask_path
        
        mask_path = os.path.join(image_dir, f"{pattern}_{name_without_ext}{ext}")
        if os.path.exists(mask_path):
            return mask_path
    
    # Strategy 2: Check 'masks' or 'labels' subfolder
    for mask_folder in ['masks', 'mask', 'labels', 'label', 'gt']:
        parent_dir = os.path.dirname(image_dir)
        mask_path = os.path.join(parent_dir, mask_folder, image_name)
        if os.path.exists(mask_path):
            return mask_path
    
    # Strategy 3: Assume every other file is a mask (common in HATs data)
    # Skip this for now - user should specify structure
    
    return None


def generate_csv_from_image_mask_pairs(data_root, output_csv, split='train'):
    """
    Generate CSV assuming each folder has images and corresponding masks.
    
    For HATs-style data where masks are in the same folder or paired.
    """
    data_list = []
    
    split_dir = os.path.join(data_root, split)
    
    if not os.path.exists(split_dir):
        print(f"Warning: {split_dir} does not exist!")
        return
    
    # Iterate through task folders
    task_folders = sorted([f for f in os.listdir(split_dir) 
                          if os.path.isdir(os.path.join(split_dir, f))])
    
    for task_folder in task_folders:
        task_id = get_task_id_from_folder(task_folder)
        if task_id == -1:
            print(f"Warning: Could not determine task_id for folder {task_folder}")
            continue
        
        task_path = os.path.join(split_dir, task_folder)
        
        # Iterate through scale/stain folders
        scale_folders = sorted([f for f in os.listdir(task_path) 
                               if os.path.isdir(os.path.join(task_path, f))])
        
        for scale_folder in scale_folders:
            scale_id = get_scale_id_from_folder(scale_folder)
            if scale_id == -1:
                print(f"Warning: Could not determine scale_id for folder {scale_folder}")
                continue
            
            scale_path = os.path.join(task_path, scale_folder)
            
            # Find all images in this folder
            all_files = []
            for ext in IMAGE_EXTENSIONS:
                all_files.extend(glob.glob(os.path.join(scale_path, ext)))
                all_files.extend(glob.glob(os.path.join(scale_path, '**', ext), recursive=True))
            
            all_files = sorted(list(set(all_files)))
            
            # Filter to only images (not masks)
            image_files = [f for f in all_files 
                          if not any(pattern in os.path.basename(f).lower() 
                                   for pattern in ['mask', 'label', 'gt', 'seg'])]
            
            for image_path in image_files:
                mask_path = find_mask_for_image(image_path)
                
                if mask_path is None:
                    # Try to find mask with same name pattern
                    # This handles cases where images and masks are interleaved
                    image_name = os.path.basename(image_path)
                    name_base = os.path.splitext(image_name)[0]
                    
                    # Look for any file with 'mask' in name
                    possible_masks = [f for f in all_files 
                                     if name_base in os.path.basename(f) 
                                     and any(p in os.path.basename(f).lower() 
                                            for p in ['mask', 'label'])]
                    if possible_masks:
                        mask_path = possible_masks[0]
                
                if mask_path is None:
                    print(f"Warning: No mask found for {image_path}")
                    continue
                
                # Generate sample name
                name = f"{task_folder}_{scale_folder}_{os.path.splitext(os.path.basename(image_path))[0]}"
                
                data_list.append({
                    'image_path': os.path.abspath(image_path),
                    'label_path': os.path.abspath(mask_path),
                    'name': name,
                    'task_id': task_id,
                    'scale_id': scale_id,
                })
    
    # Create DataFrame and save
    df = pd.DataFrame(data_list)
    df.to_csv(output_csv, index=False)
    
    print(f"Generated {output_csv} with {len(df)} samples")
    print(f"Task distribution: {df['task_id'].value_counts().to_dict()}")
    print(f"Scale distribution: {df['scale_id'].value_counts().to_dict()}")
    
    return df


def generate_csv_from_separate_folders(data_root, output_csv, split='train',
                                       image_folder='images', mask_folder='masks'):
    """
    Generate CSV when images and masks are in separate folders.
    
    Structure:
    ├── train/
    │   ├── 1_0_1_dt/
    │   │   ├── HE/
    │   │   │   ├── images/
    │   │   │   │   └── *.png
    │   │   │   └── masks/
    │   │   │       └── *.png
    """
    data_list = []
    
    split_dir = os.path.join(data_root, split)
    
    if not os.path.exists(split_dir):
        print(f"Warning: {split_dir} does not exist!")
        return
    
    # Iterate through task folders
    task_folders = sorted([f for f in os.listdir(split_dir) 
                          if os.path.isdir(os.path.join(split_dir, f))])
    
    for task_folder in task_folders:
        task_id = get_task_id_from_folder(task_folder)
        if task_id == -1:
            print(f"Warning: Could not determine task_id for folder {task_folder}")
            continue
        
        task_path = os.path.join(split_dir, task_folder)
        
        # Iterate through scale/stain folders
        scale_folders = sorted([f for f in os.listdir(task_path) 
                               if os.path.isdir(os.path.join(task_path, f))])
        
        for scale_folder in scale_folders:
            scale_id = get_scale_id_from_folder(scale_folder)
            if scale_id == -1:
                print(f"Warning: Could not determine scale_id for folder {scale_folder}")
                continue
            
            images_path = os.path.join(task_path, scale_folder, image_folder)
            masks_path = os.path.join(task_path, scale_folder, mask_folder)
            
            if not os.path.exists(images_path):
                print(f"Warning: Images folder not found: {images_path}")
                continue
            
            if not os.path.exists(masks_path):
                print(f"Warning: Masks folder not found: {masks_path}")
                continue
            
            # Find all images
            all_images = []
            for ext in IMAGE_EXTENSIONS:
                all_images.extend(glob.glob(os.path.join(images_path, ext)))
            
            for image_path in sorted(all_images):
                image_name = os.path.basename(image_path)
                
                # Find corresponding mask
                mask_path = os.path.join(masks_path, image_name)
                
                if not os.path.exists(mask_path):
                    # Try without extension match
                    name_base = os.path.splitext(image_name)[0]
                    possible_masks = glob.glob(os.path.join(masks_path, f"{name_base}.*"))
                    if possible_masks:
                        mask_path = possible_masks[0]
                    else:
                        print(f"Warning: No mask found for {image_path}")
                        continue
                
                name = f"{task_folder}_{scale_folder}_{os.path.splitext(image_name)[0]}"
                
                data_list.append({
                    'image_path': os.path.abspath(image_path),
                    'label_path': os.path.abspath(mask_path),
                    'name': name,
                    'task_id': task_id,
                    'scale_id': scale_id,
                })
    
    # Create DataFrame and save
    df = pd.DataFrame(data_list)
    df.to_csv(output_csv, index=False)
    
    print(f"Generated {output_csv} with {len(df)} samples")
    print(f"Task distribution: {df['task_id'].value_counts().to_dict()}")
    print(f"Scale distribution: {df['scale_id'].value_counts().to_dict()}")
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Generate CSV data list for TransNetR')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Root directory containing train/ and val/ folders')
    parser.add_argument('--output_dir', type=str, default='data',
                       help='Output directory for CSV files')
    parser.add_argument('--mode', type=str, default='paired', choices=['paired', 'separate'],
                       help='Data organization mode: paired (images/masks in same folder) or separate (in different folders)')
    parser.add_argument('--image_folder', type=str, default='images',
                       help='Image folder name (for separate mode)')
    parser.add_argument('--mask_folder', type=str, default='masks',
                       help='Mask folder name (for separate mode)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate CSVs for train and val
    for split in ['train', 'val']:
        output_csv = os.path.join(args.output_dir, f'{split}_data_list.csv')
        
        if args.mode == 'paired':
            generate_csv_from_image_mask_pairs(args.data_root, output_csv, split)
        else:
            generate_csv_from_separate_folders(args.data_root, output_csv, split,
                                              args.image_folder, args.mask_folder)
    
    print("\nCSV generation complete!")
    print(f"Train CSV: {os.path.join(args.output_dir, 'train_data_list.csv')}")
    print(f"Val CSV: {os.path.join(args.output_dir, 'val_data_list.csv')}")


if __name__ == '__main__':
    main()
