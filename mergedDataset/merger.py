import os
import json
import random
from datetime import datetime
from PIL import Image

# ==============================================================================
# CONFIGURATIONS & FIXED HEADERS
# ==============================================================================
BASE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles"
OUTPUT_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset"

# Fixed custom headers assigned for different modes
TEST_HEADER = '{"type": "dataset", "task": "pose", "name": "Universal_Roadside_3D_Detector", "description": "4-point bottom-cube pose estimation for roadside traffic monitoring", "url": "https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector", "path": "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/TestTrain", "class_names": {"0": "car", "1": "pedestrian", "2": "bike", "3": "Trucks", "4": "Buses"}, "kpt_shape": [4, 3], "bytes": 0, "version": 0, "created_at": "2026-05-05T00:00:00Z", "updated_at": "2026-05-05T00:00:00Z"}'
MAIN_HEADER = '{"type": "dataset", "task": "pose", "name": "Universal_Roadside_3D_Detector", "description": "4-point bottom-cube pose estimation for roadside traffic monitoring", "url": "https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector", "path": "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/Train", "class_names": {"0": "car", "1": "pedestrian", "2": "bike", "3": "Trucks", "4": "Buses"}, "kpt_shape": [4, 3], "bytes": 0, "version": 0, "created_at": "2026-05-05T00:00:00Z", "updated_at": "2026-05-05T00:00:00Z"}'

# File lists
INFRASIDE_MANUAL_FILES = [
    "/dair-v2x/dair-v2x_infraside.ndjson",
    "/lumpi/lumpi_infraside.ndjson",
    "/roscenes/roscenes_infraside_absolute_paths.ndjson",
    "/urbaning_v2x/urbaning_v2x_infraside.ndjson",
    #"/v2x-seq/v2x-seq_infraside.ndjson", Excluded
    "/v2xradar/v2xradar_infraside.ndjson"
]

CARSIDE_MANUAL_FILES = [
    "/dair-v2x/dair-v2x_carside.ndjson",
    "/urbaning_v2x/urbaning_v2x_carside.ndjson",
    #"/v2x-seq/v2x-seq_carside.ndjson", Excluded
    "/zod/zod_carside.ndjson"
]

IS_TEST_MODE = False         
TEST_MODE_LIMIT = 5000       

CARSIDE_RATIO = 0.3 

# InfraSide independent split configurations (Must sum up to 1.0)
INFRA_TRAIN_RATIO = 0.8
INFRA_VAL_RATIO = 0.1
INFRA_TEST_RATIO = 0.1

# CarSide independent split configurations (Must sum up to 1.0)
CAR_TRAIN_RATIO = 0.8
CAR_VAL_RATIO = 0.2

VALIDATE_IMAGES = True       

IMAGE_PATH_KEY = "file"
WIDTH_KEY = "width"
HEIGHT_KEY = "height"
SPLIT_KEY = "split"

# ==============================================================================
# LOGGING SYSTEM (ERRORS ONLY)
# ==============================================================================
errors_list = []

def log_error(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    errors_list.append(f"[{timestamp}] ERROR: {message}")

def write_final_log():
    log_file_path = os.path.join(OUTPUT_DIR, "merge_process.log")
    with open(log_file_path, 'w', encoding='utf-8') as f:
        f.write("=== ERROR LOGS ===\n")
        for err in errors_list:
            f.write(err + "\n")

# ==============================================================================
# DATASET LOADING WITH READ VERIFICATION
# ==============================================================================
def load_manual_files(file_list, label_name):
    valid_files = []
    print(f"\nVerifying {label_name} files:")
    
    for rel_path in file_list:
        clean_rel_path = rel_path.lstrip("/")
        full_path = os.path.join(BASE_DIR, clean_rel_path)
        
        if os.path.exists(full_path):
            try:
                with open(full_path, 'r', encoding='utf-8') as f:
                    f.readline()
                print(f"  [SUCCESS] Successfully read: {rel_path}")
                valid_files.append(full_path)
            except Exception as e:
                print(f"  [FAILED] Found but could not read: {rel_path}")
                log_error(f"File unreadable: {full_path}. System Error: {str(e)}")
        else:
            print(f"  [FAILED] File does not exist: {rel_path}")
            
    return valid_files

# ==============================================================================
# IMAGE VALIDATION & EXTRACTION
# ==============================================================================
def process_and_validate_line(line, file_path):
    if not line.strip():
        return None
        
    try:
        data = json.loads(line)
    except Exception as e:
        log_error(f"Failed to parse JSON line in {file_path}. Error: {str(e)}")
        return None

    img_p = data.get(IMAGE_PATH_KEY, '')
    if not img_p:
        log_error(f"Missing {IMAGE_PATH_KEY} in file {file_path}.")
        return None

    if VALIDATE_IMAGES:
        if not os.path.exists(img_p):
            log_error(f"Image path does not exist: {img_p}")
            return None
            
        try:
            with Image.open(img_p) as img:
                detected_w, detected_h = img.size
                
            declared_w = data.get(WIDTH_KEY)
            declared_h = data.get(HEIGHT_KEY)
            
            if declared_w != detected_w or declared_h != detected_h:
                log_error(f"Dimension mismatch for {img_p}. Declared: {declared_w}x{declared_h}, Detected: {detected_w}x{detected_h}")
                data[WIDTH_KEY] = detected_w
                data[HEIGHT_KEY] = detected_h
                return json.dumps(data)
        except Exception as e:
            log_error(f"Corrupted image or failed to open {img_p}. Error: {str(e)}")
            return None

    return line.strip()

# ==============================================================================
# MAIN ENGINE
# ==============================================================================
def merge_datasets():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    infraside_files = load_manual_files(INFRASIDE_MANUAL_FILES, "InfraSide")
    carside_files = load_manual_files(CARSIDE_MANUAL_FILES, "CarSide")
    
    infra_lines = []
    car_lines = []

    # 1. Ingest and validate all verified InfraSide data
    print("\nProcessing InfraSide files...")
    for file_path in infraside_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            if not lines or len(lines) <= 1:
                continue
            for line in lines[1:]:
                processed = process_and_validate_line(line, file_path)
                if processed:
                    infra_lines.append(processed)

    # 2. Ingest and validate all verified CarSide data
    print("Processing CarSide files...")
    for file_path in carside_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            if not lines or len(lines) <= 1:
                continue
            for line in lines[1:]:
                processed = process_and_validate_line(line, file_path)
                if processed:
                    car_lines.append(processed)

    # ==============================================================================
    # 3. ABSOLUTE PROPORTIONAL SELECTION (TAKE ALL INFRA, ADD 30% CAR ON TOP)
    # ==============================================================================
    if IS_TEST_MODE:
        # In Test Mode, satisfy the 30% ratio mathematically inside the total limit
        max_infra_allowed = int(TEST_MODE_LIMIT / (1.0 + CARSIDE_RATIO))
        if len(infra_lines) > max_infra_allowed:
            selected_infra = random.sample(infra_lines, max_infra_allowed)
        else:
            selected_infra = infra_lines
        exact_car_needed = int(len(selected_infra) * CARSIDE_RATIO)
    else:
        # --- اینجا تغییر اصلی اعمال شد: انتخاب ۱۰۰ درصد دیتای زیرساخت بدون محدودیت ---
        selected_infra = infra_lines
        exact_car_needed = int(len(selected_infra) * CARSIDE_RATIO)
    
    # Slice the required CarSide pool
    if len(car_lines) > exact_car_needed:
        selected_car = random.sample(car_lines, exact_car_needed)
    else:
        log_error("Insufficient CarSide pool to meet the mathematical ratio. Taking all available.")
        selected_car = car_lines

    # 4. Inject splits and tags for InfraSide (Train 80% / Val 10% / Test 10%)
    final_infra_lines = []
    for line in selected_infra:
        try:
            data = json.loads(line)
            data["source_origin"] = "infraside"
            
            rand_val = random.random()
            if rand_val < INFRA_TRAIN_RATIO:
                data[SPLIT_KEY] = "train"
            elif rand_val < (INFRA_TRAIN_RATIO + INFRA_VAL_RATIO):
                data[SPLIT_KEY] = "val"
            else:
                data[SPLIT_KEY] = "test"
                
            final_infra_lines.append(json.dumps(data))
        except Exception as e:
            log_error(f"Failed processing InfraSide split injection: {str(e)}")

    # 5. Inject splits and tags for CarSide (Train 80% / Val 20%)
    final_car_lines = []
    for line in selected_car:
        try:
            data = json.loads(line)
            data["source_origin"] = "carside"
            
            if random.random() < CAR_TRAIN_RATIO:
                data[SPLIT_KEY] = "train"
            else:
                data[SPLIT_KEY] = "val"
                
            final_car_lines.append(json.dumps(data))
        except Exception as e:
            log_error(f"Failed processing CarSide split injection: {str(e)}")

    # 6. Combine and shuffle final data pool
    final_merged_pool = final_infra_lines + final_car_lines
    random.shuffle(final_merged_pool)

    # Select output filename and appropriate header text
    if IS_TEST_MODE:
        output_filename = "testMerged.ndjson"
        selected_header = TEST_HEADER
    else:
        output_filename = "finalMerged.ndjson"
        selected_header = MAIN_HEADER

    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    print(f"Writing merged data to {output_filename}...")
    with open(output_path, 'w', encoding='utf-8') as out_f:
        out_f.write(selected_header + "\n")
        for line in final_merged_pool:
            out_f.write(line + "\n")

    # ==============================================================================
    # 7. LIVE STATISTICS COMPUTATION
    # ==============================================================================
    stat_infra = 0
    stat_car = 0
    stat_infra_splits = {"train": 0, "val": 0, "test": 0}
    stat_car_splits = {"train": 0, "val": 0, "test": 0}

    for line in final_merged_pool:
        try:
            data = json.loads(line)
            origin = data.get("source_origin", "")
            current_split = data.get(SPLIT_KEY, "train")
            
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

    total_stats_count = len(final_merged_pool)
    print("\n================ DATASET METRICS & STATISTICS ================")
    print(f"Total Combined Records Written: {total_stats_count}")
    if total_stats_count > 0:
        p_infra = (stat_infra / total_stats_count) * 100
        p_car = (stat_car / total_stats_count) * 100
        print(f"InfraSide Dataset Ratio       : {p_infra:.2f}% ({stat_infra} lines)")
        print(f"CarSide Dataset Ratio         : {p_car:.2f}% ({stat_car} lines)")
        
        if stat_infra > 0:
            print(f"  -> InfraSide Splits Distribution -> Train: {(stat_infra_splits['train']/stat_infra)*100:.2f}% | Val: {(stat_infra_splits['val']/stat_infra)*100:.2f}% | Test: {(stat_infra_splits['test']/stat_infra)*100:.2f}%")
        if stat_car > 0:
            print(f"  -> CarSide Splits Distribution   -> Train: {(stat_car_splits['train']/stat_car)*100:.2f}% | Val: {(stat_car_splits['val']/stat_car)*100:.2f}% | Test: {(stat_car_splits['test']/stat_car)*100:.2f}%")
    print("==============================================================")

    write_final_log()

if __name__ == "__main__":
    merge_datasets()