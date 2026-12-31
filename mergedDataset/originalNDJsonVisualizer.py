import os
import json
import shutil
import cv2

# ==============================================================================
# CONFIGURATIONS
# ==============================================================================
BASE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles"
OUTPUT_DEBUG_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/DebugSourcesVisualizations"

NUM_SAMPLES_PER_FILE = 50

INFRASIDE_MANUAL_FILES = [
    "/dair-v2x/dair-v2x_infraside.ndjson",
    "/lumpi/lumpi_infraside.ndjson",
    "/roscenes/roscenes_infraside_absolute_paths.ndjson",
    "/urbaning_v2x/urbaning_v2x_infraside.ndjson",
    "/v2x-seq/v2x-seq_infraside.ndjson",
    "/v2xradar/v2xradar_infraside.ndjson"
]

CARSIDE_MANUAL_FILES = [
    "/dair-v2x/dair-v2x_carside.ndjson",
    "/urbaning_v2x/urbaning_v2x_carside.ndjson",
    "/v2x-seq/v2x-seq_carside.ndjson",
    "/zod/zod_carside.ndjson"
]

CLASS_MAPPING = {0: "car", 1: "pedestrian", 2: "bike", 3: "Trucks", 4: "Buses"}

# ==============================================================================
# CORE DEBUG VISUALIZER FUNCTION
# ==============================================================================
def debug_and_visualize_source_files(file_list, category_name):
    print(f"\n==================== DEBUGGING {category_name.upper()} SOURCES ====================")
    
    for rel_path in file_list:
        clean_rel_path = rel_path.lstrip("/")
        full_ndjson_path = os.path.join(BASE_DIR, clean_rel_path)
        
        if not os.path.exists(full_ndjson_path):
            print(f" File not found, skipping: {rel_path}")
            continue
            
        # Create a unique subfolder for this specific dataset file
        file_slug = os.path.splitext(clean_rel_path.replace("/", "_"))[0]
        dataset_output_dir = os.path.join(OUTPUT_DEBUG_DIR, category_name, file_slug)
        
        if os.path.exists(dataset_output_dir):
            shutil.rmtree(dataset_output_dir)
        os.makedirs(dataset_output_dir, exist_ok=True)
        
        print(f" Processing source file: {rel_path}")
        print(f"   -> Saving samples to: {dataset_output_dir}")
        
        success_draws = 0
        line_counter = 0
        
        with open(full_ndjson_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        for line in lines[1:]:
            if success_draws >= NUM_SAMPLES_PER_FILE:
                break
                
            line_counter += 1
            if not line.strip():
                continue
                
            try:
                data = json.loads(line)
                if data.get("type") != "image":
                    continue
                    
                img_path = data.get("file", "")
                if not img_path or not os.path.exists(img_path):
                    continue
                    
                img = cv2.imread(img_path)
                if img is None:
                    continue
                    
                h_img, w_img, _ = img.shape
                annotations = data.get("annotations", {})
                pose_list = annotations.get("pose", [])
                
                for obj in pose_list:
                    if not isinstance(obj, list) or len(obj) < 5:
                        continue
                        
                    cls_id = int(obj[0])
                    cls_name = CLASS_MAPPING.get(cls_id, f"unknown_{cls_id}")
                    
                    # Extract bounding metrics
                    # Let's check both standard center format and catch anomalies via printing if needed
                    val1, val2, val3, val4 = obj[1], obj[2], obj[3], obj[4]
                    
                    # Standard conversion assuming [x_center, y_center, w, h] normalized
                    x_center = val1 * w_img
                    y_center = val2 * h_img
                    obj_w = val3 * w_img
                    obj_h = val4 * h_img
                    
                    x1 = int(x_center - (obj_w / 2))
                    y1 = int(y_center - (obj_h / 2))
                    x2 = int(x_center + (obj_w / 2))
                    y2 = int(y_center + (obj_h / 2))
                    
                    # Check for out-of-bounds or formatting bugs (e.g. if coords are already absolute or xyxy)
                    if x1 < -w_img or x2 > w_img * 2 or y1 < -h_img or y2 > h_img * 2:
                        print(f"Potential layout mismatch in {rel_path} at line {line_counter}: values=[{val1}, {val2}, {val3}, {val4}]")
                    
                    # Draw Box and label
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, cls_name, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Draw Pose points (Bottom-Cube Keypoints)
                    kpt_data = obj[5:]
                    num_kpts = len(kpt_data) // 3
                    for k_idx in range(min(num_kpts, 4)):
                        kp_x = int(kpt_data[k_idx * 3] * w_img)
                        kp_y = int(kpt_data[k_idx * 3 + 1] * h_img)
                        vis = kpt_data[k_idx * 3 + 2]
                        if vis > 0 and (kp_x != 0 or kp_y != 0):
                            cv2.circle(img, (kp_x, kp_y), 4, (0, 255, 255), -1)
                            cv2.putText(img, str(k_idx), (kp_x + 4, kp_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                            
                base_name = os.path.basename(img_path)
                save_path = os.path.join(dataset_output_dir, f"sample_{success_draws + 1}_{base_name}")
                cv2.imwrite(save_path, img)
                success_draws += 1
                
            except Exception as e:
                print(f"Parse error in {rel_path} at line {line_counter}: {str(e)}")
                continue

# ==============================================================================
# EXECUTION LAYOUT
# ==============================================================================
if __name__ == "__main__":
    if os.path.exists(OUTPUT_DEBUG_DIR):
        shutil.rmtree(OUTPUT_DEBUG_DIR)
    os.makedirs(OUTPUT_DEBUG_DIR, exist_ok=True)
    
    debug_and_visualize_source_files(INFRASIDE_MANUAL_FILES, "infraside")
    debug_and_visualize_source_files(CARSIDE_MANUAL_FILES, "carside")
    print(f"\n All source visualizations are generated inside: {OUTPUT_DEBUG_DIR}")