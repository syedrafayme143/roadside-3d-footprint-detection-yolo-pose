import os
import json

TARGET_FILE = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/finalMerged.ndjson"

def analyze_generated_dataset(file_path):
    if not os.path.exists(file_path):
        print(f" File not found: {file_path}")
        return

    print(f"Analyzing dataset file: {file_path} ...")
    
    stat_infra = 0
    stat_car = 0
    stat_infra_splits = {"train": 0, "val": 0, "test": 0}
    stat_car_splits = {"train": 0, "val": 0, "test": 0}
    
    split_image_counts = {"train": 0, "val": 0, "test": 0}
    split_class_counts = {
        "train": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0},
        "val": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0},
        "test": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    }
    class_labels_mapping = {0: "car", 1: "pedestrian", 2: "bike", 3: "Trucks", 4: "Buses"}

    total_lines_read = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
                
            try:
                data = json.loads(line)
                if data.get("type") == "dataset":
                    continue
                    
                total_lines_read += 1
                origin = data.get("source_origin", "unknown")
                current_split = data.get("split", "train")
                
                if current_split in split_image_counts:
                    split_image_counts[current_split] += 1
                
                annotations = data.get("annotations", {})
                pose_list = annotations.get("pose", [])
                for obj in pose_list:
                    if isinstance(obj, list) and len(obj) > 0:
                        c_id = int(obj[0])
                        if c_id in split_class_counts[current_split]:
                            split_class_counts[current_split][c_id] += 1
                
                if origin == "infraside":
                    stat_infra += 1
                    if current_split in stat_infra_splits:
                        stat_infra_splits[current_split] += 1
                elif origin == "carside":
                    stat_car += 1
                    if current_split in stat_car_splits:
                        stat_car_splits[current_split] += 1
            except:
                continue

    print("\n================ DATASET METRICS & STATISTICS ================")
    print(f"Total Combined Records Found: {total_lines_read}")
    if total_lines_read > 0:
        p_infra = (stat_infra / total_lines_read) * 100
        p_car = (stat_car / total_lines_read) * 100
        print(f"InfraSide Dataset Ratio       : {p_infra:.2f}% ({stat_infra} lines)")
        print(f"CarSide Dataset Ratio         : {p_car:.2f}% ({stat_car} lines)")
        
        if stat_infra > 0:
            print(f"  -> InfraSide Splits Distribution -> Train: {(stat_infra_splits['train']/stat_infra)*100:.2f}% | Val: {(stat_infra_splits['val']/stat_infra)*100:.2f}% | Test: {(stat_infra_splits['test']/stat_infra)*100:.2f}%")
        if stat_car > 0:
            print(f"  -> CarSide Splits Distribution   -> Train: {(stat_car_splits['train']/stat_car)*100:.2f}% | Val: {(stat_car_splits['val']/stat_car)*100:.2f}% | Test: {(stat_car_splits['test']/stat_car)*100:.2f}%")
    
    print("\n---------------- DETAILED SPLITS ANALYSIS ----------------")
    for sp in ["train", "val", "test"]:
        img_cnt = split_image_counts[sp]
        print(f"\n SPLIT: {sp.upper()} (Total Images: {img_cnt})")
        sp_total_objs = sum(split_class_counts[sp].values())
        print(f"  Total Extracted Objects: {sp_total_objs}")
        
        for cid, cname in class_labels_mapping.items():
            ccnt = split_class_counts[sp][cid]
            cperc = (ccnt / sp_total_objs * 100) if sp_total_objs > 0 else 0.0
            print(f"    - {cname:<12}: {ccnt:<6} ({cperc:.2f}%)")
            
    print("==============================================================")

if __name__ == "__main__":
    analyze_generated_dataset(TARGET_FILE)