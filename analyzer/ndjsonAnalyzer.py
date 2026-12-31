import json
import os
import random
import glob
import time
import cv2
import numpy as np

def log_local_issue(errors_list, issue_title, details, line_num=None):
    prefix = f"LINE {line_num} | " if line_num is not None else ""
    errors_list.append(f"{prefix}[{issue_title}] {details}")

def analyze_and_visualize(base_dir, target_folders):
    vis_base_dir = os.path.join(os.path.dirname(__file__), "ndjson_visualizations")
    os.makedirs(vis_base_dir, exist_ok=True)
    
    ndjson_files = []
    for folder in target_folders:
        folder_path = os.path.join(base_dir, folder)
        search_path = os.path.join(folder_path, "**", "*.ndjson")
        found_files = glob.glob(search_path, recursive=True)
        ndjson_files.extend(found_files)

    if not ndjson_files:
        print(f"Error: No NDJSON files found for specified folders in {base_dir}")
        return

    class_mapping = {0: 'car', 1: 'pedestrian', 2: 'bike', 3: 'trucks', 4: 'buses'}
    kpt_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)] 
    
    print(f"System: Found {len(ndjson_files)} files total across targeted folders.")

    dataset_groups = {}
    for file_path in ndjson_files:
        folder_name = os.path.basename(os.path.dirname(file_path))
        if folder_name not in dataset_groups:
            dataset_groups[folder_name] = []
        dataset_groups[folder_name].append(file_path)

    for dataset_name, files in dataset_groups.items():
        current_folder_path = os.path.join(base_dir, dataset_name)
        print(f"\n==================================================")
        print(f"Opening dataset folder for analysis: {dataset_name}")
        print(f"Current directory path: {current_folder_path}")
        print(f"==================================================")

        for file_path in files:
            filename = os.path.basename(file_path)
            unique_id = f"{dataset_name}_{filename.replace('.ndjson', '')}"
            dataset_vis_dir = os.path.join(vis_base_dir, unique_id)
            os.makedirs(dataset_vis_dir, exist_ok=True)
            
            print(f"\n--- Analyzing file: {filename} inside folder: {dataset_name} ---")
            print("Calculating total lines for progress tracking...")
            
            local_errors = []
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    total_lines = sum(1 for _ in f)
            except Exception as e:
                print(f"Error: Failed to read {filename}: {e}")
                log_local_issue(local_errors, "FILE_READ_FAILED", str(e))
                
                error_file_path = os.path.join(dataset_vis_dir, f"{unique_id}_errors.log")
                with open(error_file_path, 'w', encoding='utf-8') as ef:
                    ef.write(f"[CRITICAL] File read failed: {str(e)}\n")
                continue
                
            print(f"Total lines found: {total_lines}")
            
            total_images = 0
            splits = {}
            class_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
            valid_image_entries = []

            start_time = time.time()
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_idx, line in enumerate(f, start=1):
                    if line_idx % 2000 == 0 or line_idx == total_lines:
                        elapsed = time.time() - start_time
                        speed = line_idx / elapsed if elapsed > 0 else 0
                        percent = (line_idx / total_lines) * 100
                        remaining_lines = total_lines - line_idx
                        eta = remaining_lines / speed if speed > 0 else 0
                        print(f"   [Progress: {percent:.1f}%] Scanned {line_idx}/{total_lines} lines | Speed: {speed:.0f} lines/sec | ETA: {eta:.1f}s")

                    clean_line = line.strip()
                    if not clean_line:
                        continue
                    
                    try:
                        data = json.loads(clean_line)
                    except Exception as e:
                        log_local_issue(local_errors, "CORRUPTED_JSON_LINE", f"Line cannot be parsed as valid JSON.", line_idx)
                        continue

                    if line_idx == 1:
                        if data.get("type") != "dataset":
                            log_local_issue(local_errors, "MISSING_HEADER", "First line is not type='dataset'", line_idx)
                        continue

                    if data.get("type") == "image":
                        total_images += 1
                        split = data.get("split", "unknown").lower()
                        splits[split] = splits.get(split, 0) + 1
                        
                        annotations = data.get("annotations", {}).get("pose", [])
                        if not annotations:
                            log_local_issue(local_errors, "EMPTY_ANNOTATIONS", "Image has no targets labeled inside pose array.", line_idx)
                        
                        valid_image_entries.append((line_idx, data))
                        
                        for ann in annotations:
                            try:
                                cid = int(ann[0])
                                if cid in class_counts:
                                    class_counts[cid] += 1
                                else:
                                    log_local_issue(local_errors, "INVALID_CLASS_ID", f"Class ID '{cid}' is out of 0-4 scale.", line_idx)
                            except Exception:
                                log_local_issue(local_errors, "BAD_ANNOTATION_STRUCTURE", "Failed parsing target row components.", line_idx)

            print(f"\nScan finished for file {filename} in {time.time() - start_time:.1f}s")
            print(f"   Total Image Frames: {total_images}")
            print(f"   Splits Balance: {splits}")
            
            found_objects = {class_mapping[k]: v for k, v in class_counts.items() if v > 0}
            print(f"   Objects Found: {found_objects}")

            summary_file_path = os.path.join(dataset_vis_dir, f"{unique_id}_analysis_report.txt")
            with open(summary_file_path, 'w', encoding='utf-8') as sf:
                sf.write(f"Dataset Name: {dataset_name}\n")
                sf.write(f"File Name: {filename}\n")
                sf.write(f"Total Scanned Lines: {total_lines}\n")
                sf.write(f"Total Image Entries: {total_images}\n")
                sf.write(f"Data Splits Summary:\n{json.dumps(splits, indent=4)}\n\n")
                sf.write(f"Class Counts Summary:\n{json.dumps(found_objects, indent=4)}\n")
            print(f"   Saved individual report to: {summary_file_path}")

            if not valid_image_entries:
                error_file_path = os.path.join(dataset_vis_dir, f"{unique_id}_errors.log")
                with open(error_file_path, 'w', encoding='utf-8') as ef:
                    for err in local_errors:
                        ef.write(err + "\n")
                continue

            sample_size = min(50, len(valid_image_entries))
            sampled_entries = random.sample(valid_image_entries, sample_size)
            
            print(f"   Rendering {sample_size} random verification samples...")

            for idx, (orig_line_num, img_data) in enumerate(sampled_entries, start=1):
                img_path = img_data.get("file", "")
                img_w = img_data.get("width")
                img_h = img_data.get("height")

                if not os.path.exists(img_path):
                    log_local_issue(local_errors, "IMAGE_NOT_FOUND", f"Path '{img_path}' does not exist on workstation.", orig_line_num)
                    continue

                img = cv2.imread(img_path)
                if img is None:
                    log_local_issue(local_errors, "IMAGE_LOAD_FAILED", f"CV2 failed reading image file from '{img_path}'", orig_line_num)
                    continue

                actual_h, actual_w = img.shape[:2]
                if img_w != actual_w or img_h != actual_h:
                    log_local_issue(local_errors, "DIMENSION_MISMATCH", f"Meta size ({img_w}x{img_h}) != Actual size ({actual_w}x{actual_h})", orig_line_num)

                annotations = img_data.get("annotations", {}).get("pose", [])
                for ann in annotations:
                    if len(ann) < 5:
                        continue
                    
                    cid, cx, cy, w, h = ann[0], ann[1], ann[2], ann[3], ann[4]
                    x1 = int((cx - w / 2) * actual_w)
                    y1 = int((cy - h / 2) * actual_h)
                    x2 = int((cx + w / 2) * actual_w)
                    y2 = int((cy + h / 2) * actual_h)

                    if cx < 0 or cx > 1 or cy < 0 or cy > 1 or w < 0 or h < 0:
                        log_local_issue(local_errors, "OUT_OF_BOUNDS_BOX", "Normalized box metrics out of [0,1] range.", orig_line_num)

                    cv2.rectangle(img, (x1, y1), (x2, y2), (135, 135, 135), 2)
                    class_lbl = class_mapping.get(int(cid), f"ID_{cid}")
                    cv2.putText(img, class_lbl, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

                    kpts_extracted = []
                    for k_idx in range(4):
                        base_offset = 5 + (k_idx * 3)
                        if base_offset + 2 >= len(ann):
                            break
                        kx, ky, kv = ann[base_offset], ann[base_offset+1], int(ann[base_offset+2])
                        px = int(kx * actual_w)
                        py = int(ky * actual_h)
                        kpts_extracted.append((px, py, kv))

                        if kv == 0:
                            continue 

                        color = kpt_colors[k_idx]
                        if kv == 1:
                            cv2.circle(img, (px, py), 5, color, 1) 
                        elif kv == 2:
                            cv2.circle(img, (px, py), 6, color, -1) 
                        
                        cv2.putText(img, f"K{k_idx}", (px + 5, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

                    if len(kpts_extracted) == 4:
                        for i in range(4):
                            p1 = kpts_extracted[i]
                            p2 = kpts_extracted[(i + 1) % 4]
                            if p1[2] > 0 and p2[2] > 0:
                                thickness = 1 if (p1[2] == 1 or p2[2] == 1) else 2
                                cv2.line(img, (p1[0], p1[1]), (p2[0], p2[1]), (0, 165, 255), thickness)

                out_img_name = f"sample_{idx}_line_{orig_line_num}.jpg"
                cv2.imwrite(os.path.join(dataset_vis_dir, out_img_name), img)
            
            error_file_path = os.path.join(dataset_vis_dir, f"{unique_id}_errors.log")
            with open(error_file_path, 'w', encoding='utf-8') as ef:
                if local_errors:
                    for err in local_errors:
                        ef.write(err + "\n")
                else:
                    ef.write("No issues or warnings found. Conversion format is fully valid.\n")
            print(f"   Saved individual error log to: {error_file_path}")
        
        print(f"Finished dataset folder: {dataset_name}. Closed and moving on.")

    print("\nAll targeted datasets processed. Please check individual folders for reports and logs.")

if __name__ == "__main__":
    BASE_NDJSON_PATH = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles"
    
    #TARGET_FOLDERS = ["lumpi", "roscenes", "urbaning_v2x", "v2xradar", "v2x-seq", "zod","dair-v2x"]
    TARGET_FOLDERS = ["v2x-seq"]
    analyze_and_visualize(BASE_NDJSON_PATH, TARGET_FOLDERS)
