import os
import json

INPUT_NDJSON = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/finalMergedPrioritizedCorrectedImages.ndjson"
LABELS_BASE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/Train/labels"

def generate_missing_yolo_txt_labels():
    if not os.path.exists(INPUT_NDJSON):
        print(f" Error: Input NDJSON file not found at: {INPUT_NDJSON}")
        return

    # Setup train/val/test directories for TXT labels
    split_folders = {
        "train": os.path.join(LABELS_BASE_DIR, "train"),
        "val": os.path.join(LABELS_BASE_DIR, "val"),
        "test": os.path.join(LABELS_BASE_DIR, "test")
    }

    for folder in split_folders.values():
        os.makedirs(folder, exist_ok=True)

    print(f" Reading layout from: {INPUT_NDJSON}")
    with open(INPUT_NDJSON, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    generated_txt_count = 0

    for line in lines[1:]:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            if data.get("type") != "image":
                continue

            abs_img_path = data.get("file", "")
            split_type = data.get("split", "train").lower()
            
            if split_type not in split_folders:
                split_type = "train"

            if not abs_img_path:
                continue

            # Get filename without extension (e.g., 000000)
            img_filename = os.path.basename(abs_img_path)
            name_idx, _ = os.path.splitext(img_filename)
            
            # Target TXT label path
            target_txt_path = os.path.join(split_folders[split_type], f"{name_idx}.txt")

            annotations = data.get("annotations", {})
            pose_list = annotations.get("pose", [])

            txt_lines_pool = []
            for obj in pose_list:
                if not isinstance(obj, list) or len(obj) < 5:
                    continue

                cls_id = int(obj[0])
                x_center = obj[1]
                y_center = obj[2]
                w = obj[3]
                h = obj[4]

                # YOLO Pose format line: class x_center y_center w h kpt1_x kpt1_y kpt1_v ...
                yolo_line = f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"

                # Append keypoints if they exist
                kpt_data = obj[5:]
                if kpt_data:
                    kpt_str_list = [f"{v:.6f}" if isinstance(v, float) else str(int(v)) for v in kpt_data]
                    yolo_line += " " + " ".join(kpt_str_list)

                txt_lines_pool.append(yolo_line)

            # Write the file even if it's empty (background image requirement)
            with open(target_txt_path, 'w', encoding='utf-8') as txt_f:
                txt_f.write("\n".join(txt_lines_pool))
            
            generated_txt_count += 1

        except Exception as e:
            continue

    print(f"\n Done! Successfully generated {generated_txt_count} YOLO TXT label files inside: {LABELS_BASE_DIR}")

if __name__ == "__main__":
    generate_missing_yolo_txt_labels()