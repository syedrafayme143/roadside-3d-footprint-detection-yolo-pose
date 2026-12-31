import os
import cv2
import glob
import shutil

# ==============================================================================
# CONFIGURATIONS
# ==============================================================================
IMAGE_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/Train/images/train"
LABEL_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/Train/labels/train"
OUTPUT_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/VisualizeYolo"

NUM_IMAGES = 50
CLASS_MAPPING = {0: "car", 1: "pedestrian", 2: "bike", 3: "Trucks", 4: "Buses"}
CLASS_COLORS = {
    0: (0, 255, 0),    
    1: (0, 0, 255),    
    2: (255, 255, 0),  
    3: (255, 0, 255),  
    4: (0, 165, 255)   
}

def visualize_yolo_pose_dataset():
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
    
    image_paths = sorted(image_paths)[:NUM_IMAGES]
    
    if not image_paths:
        print(f"Error: No images found in {IMAGE_DIR}")
        return

    print(f"Processing {len(image_paths)} images for pose visualization...")
    success_count = 0

    for idx, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(img_path)
        if img is None:
            continue

        h_img, w_img, _ = img.shape
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(LABEL_DIR, f"{base_name}.txt")

        if os.path.exists(label_path):
            with open(label_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                cls_id = int(parts[0])
                cls_name = CLASS_MAPPING.get(cls_id, f"cls_{cls_id}")
                color = CLASS_COLORS.get(cls_id, (255, 255, 255))

                x_center = float(parts[1]) * w_img
                y_center = float(parts[2]) * h_img
                obj_w = float(parts[3]) * w_img
                obj_h = float(parts[4]) * h_img

                x1 = int(x_center - (obj_w / 2))
                y1 = int(y_center - (obj_h / 2))
                x2 = int(x_center + (obj_w / 2))
                y2 = int(y_center + (obj_h / 2))

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, cls_name, (x1, max(y1 - 7, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                kpt_parts = parts[5:]
                num_kpts = len(kpt_parts) // 3

                for k_idx in range(min(num_kpts, 4)):
                    kp_x_norm = float(kpt_parts[k_idx * 3])
                    kp_y_norm = float(kpt_parts[k_idx * 3 + 1])
                    visibility = float(kpt_parts[k_idx * 3 + 2])

                    if visibility > 0 and (kp_x_norm != 0.0 or kp_y_norm != 0.0):
                        kp_x = int(kp_x_norm * w_img)
                        kp_y = int(kp_y_norm * h_img)

                        cv2.circle(img, (kp_x, kp_y), 4, (0, 255, 255), -1)
                        cv2.putText(img, str(k_idx), (kp_x + 5, kp_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        save_filename = f"vis_{idx:02d}_{base_name}.jpg"
        cv2.imwrite(os.path.join(OUTPUT_DIR, save_filename), img)
        success_count += 1

    print(f"Successfully rendered {success_count} images into: {OUTPUT_DIR}")

if __name__ == "__main__":
    visualize_yolo_pose_dataset()