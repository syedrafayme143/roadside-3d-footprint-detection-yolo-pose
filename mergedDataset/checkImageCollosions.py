import os
import json
from collections import defaultdict

TARGET_NDJSON = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/finalMergedPrioritized.ndjson"

def analyze_filename_collisions(file_path):
    if not os.path.exists(file_path):
        print(f" File not found: {file_path}")
        return

    print(f"Scanning {file_path} for filename collisions...")

    # Dictionary structures to track filenames per split
    # Structure: train_tracker[filename] = [list of unique source paths]
    train_tracker = defaultdict(list)
    val_tracker = defaultdict(list)

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
        for line in lines[1:]:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                abs_img_path = data.get("file", "")
                split_type = data.get("split", "train")
                
                if not abs_img_path:
                    continue
                    
                filename = os.path.basename(abs_img_path)
                
                if split_type == "train":
                    if abs_img_path not in train_tracker[filename]:
                        train_tracker[filename].append(abs_img_path)
                elif split_type == "val":
                    if abs_img_path not in val_tracker[filename]:
                        val_tracker[filename].append(abs_img_path)
            except:
                continue

    # Process and print stats for each split
    for split_name, tracker in [("TRAIN", train_tracker), ("VAL", val_tracker)]:
        print(f"\n==================== ANALYSIS FOR {split_name} SPLIT ====================")
        
        collision_count = 0
        total_duplicated_files_impacted = 0
        
        # Filter items where the same filename belongs to more than 1 physical path
        conflicts = {k: v for k, v in tracker.items() if len(v) > 1}
        
        if not conflicts:
            print(f"Excellent! Zero filename collisions detected in {split_name} split.")
            continue
            
        print(f" Detected {len(conflicts)} unique filenames causing collisions.")
        
        for filename, paths in conflicts.items():
            collision_count += (len(paths) - 1)
            total_duplicated_files_impacted += len(paths)
            
            print(f"\n Filename conflict: '{filename}' (Appears {len(paths)} times across different sources)")
            for idx, p in enumerate(paths, start=1):
                print(f"    {idx}. Source: {p}")
                
        print(f"\n Summary for {split_name}: {collision_count} overlapping instances resolved.")

if __name__ == "__main__":
    analyze_filename_collisions(TARGET_NDJSON)