import os
import json
from collections import defaultdict
import numpy as np

BASE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles"

INFRASIDE_MANUAL_FILES = [
    "dair-v2x/dair-v2x_infraside.ndjson",
    "lumpi/lumpi_infraside.ndjson",
    "roscenes/roscenes_infraside_absolute_paths.ndjson",
    "urbaning_v2x/urbaning_v2x_infraside.ndjson",
    "v2x-seq/v2x-seq_infraside.ndjson",
    "v2xradar/v2xradar_infraside.ndjson"
]

CARSIDE_MANUAL_FILES = [
    "dair-v2x/dair-v2x_carside.ndjson",
    "urbaning_v2x/urbaning_v2x_carside.ndjson",
    "v2x-seq/v2x-seq_carside.ndjson",
    "zod/zod_carside.ndjson"
]

CLASS_MAPPING = {0: "car", 1: "pedestrian", 2: "bike", 3: "Trucks", 4: "Buses"}

def analyze_side(file_list, side_name):
    print(f"\n==================== ANALYZING {side_name.upper()} ====================")
    
    class_counts = defaultdict(int)
    total_objects = 0
    class_widths = defaultdict(list)
    class_heights = defaultdict(list)
    
    for rel_path in file_list:
        full_path = os.path.join(BASE_DIR, rel_path.lstrip("/"))
        if not os.path.exists(full_path):
            print(f"File not found: {rel_path}")
            continue
            
        print(f"Processing: {rel_path} ...")
        with open(full_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            if not lines or len(lines) <= 1:
                continue
                
            for line in lines[1:]:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if data.get("type") != "image":
                        continue
                        
                    img_w = data.get("width", 1920)
                    img_h = data.get("height", 1080)
                    
                    annotations = data.get("annotations", {})
                    pose_list = annotations.get("pose", [])
                    
                    for obj in pose_list:
                        if not isinstance(obj, list) or len(obj) < 5:
                            continue
                            
                        cls_id = int(obj[0])
                        cls_name = CLASS_MAPPING.get(cls_id, f"unknown_{cls_id}")

                        norm_w = obj[3]
                        norm_h = obj[4]
                        pixel_w = norm_w * img_w
                        pixel_h = norm_h * img_h
                        
                        class_counts[cls_name] += 1
                        total_objects += 1
                        class_widths[cls_name].append(pixel_w)
                        class_heights[cls_name].append(pixel_h)
                except Exception as e:
                    continue

    print(f"\n--- STATS FOR {side_name.upper()} ---")
    print(f"Total Objects Detected: {total_objects}")
    
    if total_objects == 0:
        print("No objects found. Please check data alignment.")
        return
        
    for cls_id, cls_name in CLASS_MAPPING.items():
        count = class_counts[cls_name]
        percentage = (count / total_objects) * 100 if total_objects > 0 else 0
        
        widths = class_widths.get(cls_name, [])
        heights = class_heights.get(cls_name, [])
        
        avg_w = np.mean(widths) if widths else 0
        avg_h = np.mean(heights) if heights else 0
        median_w = np.median(widths) if widths else 0
        median_h = np.median(heights) if heights else 0
        
        print(f"{cls_name:<12}: {count:<6} ({percentage:.2f}%) | Avg: {avg_w:.1f}x{avg_h:.1f} px | Median: {median_w:.1f}x{median_h:.1f} px")

if __name__ == "__main__":
    analyze_side(INFRASIDE_MANUAL_FILES, "Infrastructure Side")
    analyze_side(CARSIDE_MANUAL_FILES, "Car Side")