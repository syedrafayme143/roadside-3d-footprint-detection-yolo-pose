import os
import json
import shutil

# ==============================================================================
# CONFIGURATIONS
# ==============================================================================
INPUT_NDJSON = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/finalMergedPrioritized.ndjson"
OUTPUT_NDJSON = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/finalMergedPrioritizedCorrectedImages.ndjson"
DEST_BASE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/Train/images"

REQUIRED_SPACE_GB = 40.0
IMAGE_PATH_KEY = "file"
SPLIT_KEY = "split"

# ==============================================================================
# SPACE CHECKER ENGINE
# ==============================================================================
def check_disk_space(target_path, required_gb):
    total, used, free = shutil.disk_usage(target_path)
    free_gb = free / (1024 * 1024 * 1024)
    print(f" Disk Space Status for {target_path}:")
    print(f"   -> Free Space Available: {free_gb:.2f} GB")
    print(f"   -> Required Safe Margin : {required_gb:.2f} GB")
    return free_gb >= required_gb

# ==============================================================================
# DATASET COPYSYNC & RE-INDEXER ENGINE
# ==============================================================================
def copy_and_reindex_dataset():
    dest_parent = os.path.dirname(DEST_BASE_DIR)
    if not os.path.exists(dest_parent):
        os.makedirs(dest_parent, exist_ok=True)

    if not check_disk_space(dest_parent, REQUIRED_SPACE_GB):
        print("Error: Insufficient disk space available on the target partition.")
        return

    if not os.path.exists(INPUT_NDJSON):
        print(f"Error: Input NDJSON file not found at: {INPUT_NDJSON}")
        return

    # Setup the subdirectories as requested
    split_folders = {
        "train": os.path.join(DEST_BASE_DIR, "train"),
        "val": os.path.join(DEST_BASE_DIR, "val"),
        "test": os.path.join(DEST_BASE_DIR, "test")
    }

    for folder in split_folders.values():
        os.makedirs(folder, exist_ok=True)

    print(f"\nParsing registry and migrating images to sequential layout...")
    
    new_records_pool = []
    copied_count = 0
    failed_count = 0
    global_counter = 0

    with open(INPUT_NDJSON, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Store and append the main configuration dataset header line untouched
    main_header_line = lines[0].strip()
    
    for line in lines[1:]:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            src_img_path = data.get(IMAGE_PATH_KEY, "")
            split_type = data.get(SPLIT_KEY, "train").lower()
            
            # Map unrecognized or custom split tags safely to train/val/test
            if split_type not in split_folders:
                split_type = "train"

            if not src_img_path or not os.path.exists(src_img_path):
                failed_count += 1
                continue

            # Extract ext and format name to 6-digit zero-padded index: 000000, 000001...
            _, ext = os.path.splitext(src_img_path)
            new_filename = f"{global_counter:06d}{ext}"
            global_counter += 1

            # Determine absolute destination coordinates
            target_folder = split_folders[split_type]
            abs_dest_path = os.path.join(target_folder, new_filename)

            # Perform physical file duplication
            shutil.copy2(src_img_path, abs_dest_path)
            copied_count += 1

            # Update json metadata with the new absolute physical path location
            data[IMAGE_PATH_KEY] = abs_dest_path
            new_records_pool.append(json.dumps(data))

        except Exception as e:
            failed_count += 1
            continue

    print(f"\nSaving updated absolute paths metadata index registry to disk...")
    with open(OUTPUT_JSON := OUTPUT_NDJSON, 'w', encoding='utf-8') as out_f:
        out_f.write(main_header_line + "\n")
        for rec in new_records_pool:
            out_f.write(rec + "\n")

    # ==============================================================================
    # 8. LIVE VERIFICATION LOOP
    # ==============================================================================
    print(f"\nExecuting final verification check across all written paths...")
    validated_files = 0
    broken_paths = 0

    for rec_str in new_records_pool:
        try:
            record_data = json.loads(rec_str)
            check_path = record_data.get(IMAGE_PATH_KEY, "")
            if check_path and os.path.exists(check_path):
                validated_files += 1
            else:
                broken_paths += 1
        except:
            broken_paths += 1

    print("\n================ PROCESSING JOB REPORT ================")
    print(f"Total Source Images Found    : {len(lines) - 1}")
    print(f"Successfully Copied & Saved  : {copied_count}")
    print(f"Skipped / Failed Operations  : {failed_count}")
    print(f"New Index File Written       : {OUTPUT_NDJSON}")
    print(f"-------------------------------------------------------")
    print(f" POST-MIGRATION VALIDATION RESULTS:")
    print(f"   -> Confirmed Existing Files: {validated_files}")
    print(f"   -> Missing/Broken Records  : {broken_paths}")
    print("=======================================================")

if __name__ == "__main__":
    copy_and_reindex_dataset()