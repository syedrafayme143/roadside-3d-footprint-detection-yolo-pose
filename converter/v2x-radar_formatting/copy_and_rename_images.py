#!/usr/bin/env python3
"""
Script to copy images from V2X-Radar dataset with renamed convention.
Copies images from source directory and adds 'v2xradar_' prefix to filenames.
"""

import os
import shutil
from pathlib import Path

# Define paths
SOURCE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/V2Xradar-unzipped/V2X-Radar-I/V2X-Radar-I/training/image_2"
DEST_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/convertedDatasets/V2X-Radar/images"

# Image extensions to look for
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}

def copy_and_rename_images():
    """Copy images from source to destination with v2xradar_ prefix."""
    
    # Create destination directory if it doesn't exist
    dest_path = Path(DEST_DIR)
    dest_path.mkdir(parents=True, exist_ok=True)
    print(f"Destination directory ensured: {DEST_DIR}")
    
    # Check if source directory exists
    source_path = Path(SOURCE_DIR)
    if not source_path.exists():
        print(f"ERROR: Source directory does not exist: {SOURCE_DIR}")
        return False
    
    # Get all image files from source directory
    image_files = [f for f in source_path.iterdir() 
                   if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
    
    if not image_files:
        print(f"WARNING: No image files found in {SOURCE_DIR}")
        return False
    
    print(f"Found {len(image_files)} image(s) to copy")
    
    # Copy and rename each image
    for image_file in sorted(image_files):
        original_name = image_file.name
        # Add v2xradar_ prefix to the filename
        new_name = f"v2xradar_{original_name}"
        dest_file = dest_path / new_name
        
        try:
            shutil.copy2(image_file, dest_file)
            print(f"✓ Copied: {original_name} → {new_name}")
        except Exception as e:
            print(f"✗ Error copying {original_name}: {e}")
            return False
    
    print(f"\nSuccessfully copied {len(image_files)} image(s) to {DEST_DIR}")
    return True

if __name__ == "__main__":
    success = copy_and_rename_images()
    exit(0 if success else 1)
