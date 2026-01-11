"""
Generate CSV for TransNetR Dynamic Head from flat folder structure.

Your data structure:
├── 1_0_1_dt/           # task_id=0 (dt = distal tubule)
│   ├── im_1.png
│   ├── im_1_mask_distal.png
│   ├── im_2.png
│   ├── im_2_mask_distal.png
│   └── ...
├── 1_1_1_pt/           # task_id=1 (pt = proximal tubule)
├── 1_2_0_cap/          # task_id=2 (cap = capsule)
├── 1_3_0_tuft/         # task_id=3 (tuft)
├── 1_4_1_art/          # task_id=4 (art = artery)
└── 1_5_3_ptc/          # task_id=5 (ptc = peritubular capillary)

Usage:
    python generate_csv_flat.py --data_root /path/to/data --output_csv data/train_data_list.csv
"""

import os
import glob
import argparse
import pandas as pd
from pathlib import Path
import random


# Task mapping: folder name suffix -> task_id
TASK_MAPPING = {
    'dt': 0,       # distal tubule
    'pt': 1,       # proximal tubule
    'cap': 2,      # capsule
    'tuft': 3,     # tuft
    'art': 4,      # artery
    'ptc': 5,      # peritubular capillary
}


def get_task_id_from_folder(folder_name):
    """
    Extract task_id from folder name like '1_0_1_dt' -> 'dt' -> 0
    """
    parts = folder_name.split('_')
    if len(parts) >= 1:
        task_suffix = parts[-1].lower()
        return TASK_MAPPING.get(task_suffix, -1)
    return -1


def find_mask_for_image(image_path):
    """
    Find mask for image like im_1.png -> im_1_mask_distal.png
    """
    dirname = os.path.dirname(image_path)
    basename = os.path.basename(image_path)
    name, ext = os.path.splitext(basename)
    
    # Try common mask patterns
    patterns = [
        f"{name}_mask_*{ext}",
        f"{name}_mask{ext}",
        f"mask_{name}{ext}",
        f"{name}_label{ext}",
    ]
    
    for pattern in patterns:
        masks = glob.glob(os.path.join(dirname, pattern))
        if masks:
            return masks[0]
    
    return None


def generate_csv_from_flat_folders(data_root, output_csv, scale_id=0, val_split=0.1):
    """
    Generate CSV from flat folder structure (images and masks in same folder).
    
    Args:
        data_root: Root directory containing task folders
        output_csv: Output CSV path
        scale_id: Default scale_id (if no stain subfolder structure)
        val_split: Fraction of data for validation
    """
    data_list = []
    
    # Get all task folders
    if os.path.isdir(data_root):
        folders = [f for f in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, f))]
    else:
        print(f"Error: {data_root} is not a directory")
        return None
    
    print(f"Found {len(folders)} folders in {data_root}")
    
    for folder in sorted(folders):
        folder_path = os.path.join(data_root, folder)
        
        # Get task_id from folder name
        task_id = get_task_id_from_folder(folder)
        if task_id == -1:
            print(f"Warning: Could not determine task_id for folder {folder}, skipping...")
            continue
        
        print(f"Processing {folder} -> task_id={task_id}")
        
        # Find all images (exclude masks)
        all_files = glob.glob(os.path.join(folder_path, "*.png")) + \
                    glob.glob(os.path.join(folder_path, "*.jpg")) + \
                    glob.glob(os.path.join(folder_path, "*.tif"))
        
        # Filter out masks
        image_files = [f for f in all_files 
                      if 'mask' not in os.path.basename(f).lower() 
                      and 'label' not in os.path.basename(f).lower()]
        
        print(f"  Found {len(image_files)} images")
        
        for image_path in sorted(image_files):
            mask_path = find_mask_for_image(image_path)
            
            if mask_path is None:
                print(f"  Warning: No mask found for {os.path.basename(image_path)}")
                continue
            
            name = f"{folder}_{os.path.splitext(os.path.basename(image_path))[0]}"
            
            data_list.append({
                'image_path': os.path.abspath(image_path),
                'label_path': os.path.abspath(mask_path),
                'name': name,
                'task_id': task_id,
                'scale_id': scale_id,
            })
    
    if not data_list:
        print("Error: No valid image-mask pairs found!")
        return None
    
    # Create DataFrame
    df = pd.DataFrame(data_list)
    
    # Shuffle and split train/val
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    val_size = int(len(df) * val_split)
    train_df = df.iloc[val_size:]
    val_df = df.iloc[:val_size]
    
    # Save train CSV
    train_csv = output_csv.replace('.csv', '_train.csv') if '.csv' in output_csv else output_csv + '_train.csv'
    train_df.to_csv(train_csv, index=False)
    
    # Save val CSV
    val_csv = output_csv.replace('.csv', '_val.csv') if '.csv' in output_csv else output_csv + '_val.csv'
    val_df.to_csv(val_csv, index=False)
    
    print(f"\n=== Summary ===")
    print(f"Total samples: {len(df)}")
    print(f"Train samples: {len(train_df)} -> {train_csv}")
    print(f"Val samples: {len(val_df)} -> {val_csv}")
    print(f"\nTask distribution:")
    for task_id, count in df['task_id'].value_counts().sort_index().items():
        task_name = [k for k, v in TASK_MAPPING.items() if v == task_id][0]
        print(f"  Task {task_id} ({task_name}): {count} samples")
    
    return train_df, val_df


def main():
    parser = argparse.ArgumentParser(description='Generate CSV for TransNetR from flat folders')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Root directory containing task folders (e.g., 1_0_1_dt, 1_1_1_pt, ...)')
    parser.add_argument('--output_csv', type=str, default='data/data_list.csv',
                       help='Output CSV base path (will create _train.csv and _val.csv)')
    parser.add_argument('--scale_id', type=int, default=0,
                       help='Default scale_id for all images')
    parser.add_argument('--val_split', type=float, default=0.1,
                       help='Fraction of data for validation')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output_csv) if os.path.dirname(args.output_csv) else '.', exist_ok=True)
    
    generate_csv_from_flat_folders(
        data_root=args.data_root,
        output_csv=args.output_csv,
        scale_id=args.scale_id,
        val_split=args.val_split
    )


if __name__ == '__main__':
    main()
