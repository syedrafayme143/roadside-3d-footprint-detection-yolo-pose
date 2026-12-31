import os
import json
from pathlib import Path

# ==============================================================================
# CONFIGURATIONS
# ==============================================================================
# Set this to True for test dataset, False for main dataset
IS_TEST_MODE = False  

MERGED_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset"
IMAGE_PATH_KEY = "file"
SPLIT_KEY = "split"

# ==============================================================================
# SYMLINK GENERATOR ENGINE
# ==============================================================================
def create_image_symlinks():
    # 1. Setup paths based on the active mode
    if IS_TEST_MODE:
        ndjson_path = os.path.join(MERGED_DIR, "testMerged.ndjson")
        target_base_dir = os.path.join(MERGED_DIR, "TestTrain")
    else:
        #ndjson_path = os.path.join(MERGED_DIR, "finalMerged.ndjson")
        ndjson_path = os.path.join(MERGED_DIR, "finalMergedPrioritized.ndjson")
        target_base_dir = os.path.join(MERGED_DIR, "Train")

    if not os.path.exists(ndjson_path):
        raise FileNotFoundError(f"Merged NDJSON file not found at: {ndjson_path}")

    print(f"Reading dataset configuration from: {ndjson_path}")

    # 2. Create the exact folder structure that Ultralytics YOLO layout expects
    train_images_dir = os.path.join(target_base_dir, "images", "train")
    val_images_dir = os.path.join(target_base_dir, "images", "val")
    
    os.makedirs(train_images_dir, exist_ok=True)
    os.makedirs(val_images_dir, exist_ok=True)

    symlink_count = 0
    missing_count = 0

    # 3. Parse NDJSON and map physical paths using Linux Symlinks
    with open(ndjson_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
        # Skip the first header configuration line, iterate over image objects
        for line in lines[1:]:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                abs_img_path = data.get(IMAGE_PATH_KEY, "")
                split_type = data.get(SPLIT_KEY, "train") # Fallback to train if missing
                
                if not abs_img_path or not os.path.exists(abs_img_path):
                    missing_count += 1
                    continue
                
                # Determine destination folder based on split metadata
                dest_folder = train_images_dir if split_type == "train" else val_images_dir
                img_filename = os.path.basename(abs_img_path)
                target_symlink_path = os.path.join(dest_folder, img_filename)
                
                # Create symlink if it doesn't already exist
                if not os.path.exists(target_symlink_path):
                    os.symlink(abs_img_path, target_symlink_path)
                    symlink_count += 1
            except Exception as e:
                continue

    print("\n================ SYMLINK PROCESS COMPLETE ================")
    print(f"Target Directory     : {target_base_dir}")
    print(f"New Symlinks Created : {symlink_count}")
    print(f"Skipped/Missing Files: {missing_count}")
    print("==========================================================")

if __name__ == "__main__":
    create_image_symlinks()