import os
import json

TARGET_NDJSON = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/finalMergedPrioritized.ndjson"

def calculate_total_images_size(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Scanning dataset registry to calculate total physical size...")
    
    total_bytes = 0
    total_images = 0
    missing_images = 0
    unique_paths = set()

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
        for line in lines[1:]:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                abs_img_path = data.get("file", "")
                
                if not abs_img_path:
                    continue
                
                # Using a set to ensure we don't double-count if a path is duplicated
                if abs_img_path in unique_paths:
                    continue
                
                if os.path.exists(abs_img_path):
                    total_bytes += os.path.getsize(abs_img_path)
                    total_images += 1
                    unique_paths.add(abs_img_path)
                else:
                    missing_images += 1
            except:
                continue

    total_megabytes = total_bytes / (1024 * 1024)
    total_gigabytes = total_bytes / (1024 * 1024 * 1024)

    print("\n================ DATASET VOLUME ANALYSIS ================")
    print(f"Target NDJSON File   : {file_path}")
    print(f"Total Unique Images  : {total_images}")
    print(f"Total Missing Images : {missing_images}")
    print(f"---------------------------------------------------------")
    print(f"Total Dataset Size   : {total_megabytes:.2f} MB")
    print(f"Total Dataset Size   : {total_gigabytes:.2f} GB")
    print("=========================================================")

if __name__ == "__main__":
    calculate_total_images_size(TARGET_NDJSON)