import os
import json
import random
import shutil
import cv2

# ==============================================================================
# CONFIGURATIONS
# ==============================================================================
INPUT_NDJSON = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/finalMergedPrioritizedCorrectedImages.ndjson"
VISUALIZE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/VisualizefinalMergedPrioritizedCorrectedImages"

NUM_IMAGES_TO_VISUALIZE = 100
RANDOM_SAMPLING = True  # Set to False if you want the first 50 images instead

CLASS_MAPPING = {0: "car", 1: "pedestrian", 2: "bike", 3: "Trucks", 4: "Buses"}
CLASS_COLORS = {
    0: (0, 255, 0),    # Green for cars
    1: (0, 0, 255),    # Red for pedestrians
    2: (255, 255, 0),  # Cyan for bikes
    3: (255, 0, 255),  # Magenta for Trucks
    4: (0, 165, 255)   # Orange for Buses
}

# ==============================================================================
# VISUALIZER ENGINE
# ==============================================================================
def visualize_dataset_samples():
    # 1. Clear and reset visualization directory
    if os.path.exists(VISUALIZE_DIR):
        print(f" Clearing existing visualization directory: {VISUALIZE_DIR}")
        shutil.rmtree(VISUALIZE_DIR)
    os.makedirs(VISUALIZE_DIR, exist_ok=True)

    if not os.path.exists(INPUT_NDJSON):
        print(f"Error: Input NDJSON file not found at: {INPUT_NDJSON}")
        return

    # 2. Load and filter lines
    print(f"Reading dataset from: {INPUT_NDJSON}")
    with open(INPUT_NDJSON, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    image_lines = []
    for line in lines[1:]:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            if data.get("type") == "image":
                image_lines.append(data)
        except:
            continue

    print(f" Total available images in index: {len(image_lines)}")
    
    # 3. Select samples to visualize
    if RANDOM_SAMPLING and len(image_lines) > NUM_IMAGES_TO_VISUALIZE:
        selected_samples = random.sample(image_lines, NUM_IMAGES_TO_VISUALIZE)
    else:
        selected_samples = image_lines[:NUM_IMAGES_TO_VISUALIZE]

    print(f" Generating visual overlays for {len(selected_samples)} samples...")
    success_count = 0

    # 4. Drawing loop
    for idx, sample in enumerate(selected_samples, start=1):
        img_path = sample.get("file", "")
        if not img_path or not os.path.exists(img_path):
            continue

        # Read image using OpenCV
        img = cv2.imread(img_path)
        if img is None:
            continue

        h_img, w_img, _ = img.shape
        annotations = sample.get("annotations", {})
        pose_list = annotations.get("pose", [])

        for obj in pose_list:
            if not isinstance(obj, list) or len(obj) < 5:
                continue

            cls_id = int(obj[0])
            cls_name = CLASS_MAPPING.get(cls_id, f"unknown_{cls_id}")
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))

            # Extract Normalized Bounding Box [x_center, y_center, w, h]
            x_center = obj[1] * w_img
            y_center = obj[2] * h_img
            obj_w = obj[3] * w_img
            obj_h = obj[4] * h_img

            # Convert to absolute top-left and bottom-right coords
            x1 = int(x_center - (obj_w / 2))
            y1 = int(y_center - (obj_h / 2))
            x2 = int(x_center + (obj_w / 2))
            y2 = int(y_center + (obj_h / 2))

            # Draw 2D Bounding Box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # Draw Class Label Text
            label_text = f"{cls_name}"
            cv2.putText(img, label_text, (x1, max(y1 - 7, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Extract and Draw 4-point Bottom-Cube Keypoints
            # Structure after index 5 contains keypoints: [x1, y1, v1, x2, y2, v2, ...]
            kpt_data = obj[5:]
            num_kpts = len(kpt_data) // 3

            for k_idx in range(min(num_kpts, 4)):
                kp_x_norm = kpt_data[k_idx * 3]
                kp_y_norm = kpt_data[k_idx * 3 + 1]
                visibility = kpt_data[k_idx * 3 + 2]

                # If visible or labeled (visibility > 0)
                if visibility > 0 and (kp_x_norm != 0.0 or kp_y_norm != 0.0):
                    kp_x = int(kp_x_norm * w_img)
                    kp_y = int(kp_y_norm * h_img)

                    # Draw keypoint circle and index number (0-3) for bottom-cube vertex tracking
                    cv2.circle(img, (kp_x, kp_y), 4, (0, 255, 255), -1)
                    cv2.putText(img, str(k_idx), (kp_x + 5, kp_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        # Save the rendered image
        base_name = os.path.basename(img_path)
        save_path = os.path.join(VISUALIZE_DIR, f"vis_{idx:02d}_{base_name}")
        cv2.imwrite(save_path, img)
        success_count += 1

    print("\n================ VISUALIZATION TASK REPORT ================")
    print(f"Target Output Directory : {VISUALIZE_DIR}")
    print(f"Successfully Rendered   : {success_count} images")
    print("===========================================================")

if __name__ == "__main__":
    visualize_dataset_samples()