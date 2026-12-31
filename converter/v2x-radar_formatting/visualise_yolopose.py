"""
YOLO Pose Label Visualiser (image space, no calib needed)
==========================================================
Draws on the camera1 image:
  - 2D bounding box (green)
  - 3D box projected edges (blue)
  - Class label (white text)

All values are already in normalized image space — no calib required.

Usage:
  python visualise_yolopose.py \
      --label /path/to/000000.txt \
      --image /path/to/000000.jpg
"""

import cv2
import numpy as np
import argparse
import os

CLASS_NAMES = {0: "Car", 1: "Truck", 2: "Bus", 3: "Pedestrian",
               4: "Cyclist"}

# Pairs of corner indices to draw as 3D box edges
# Corner layout (8-keypoint):
#   0: front-left-bottom   1: front-right-bottom   2: rear-right-bottom  3: rear-left-bottom
#   4: front-left-top      5: front-right-top      6: rear-right-top     7: rear-left-top
BOX_EDGES_8KPT = [
    (0,1),(3,2),(0,3),(1,2),   # bottom face
    (4,5),(7,6),(4,7),(5,6),   # top face
    (0,4),(1,5),(3,7),(2,6),   # verticals
]

# For 4-keypoint mode, only draw the bottom quadrilateral
BOX_EDGES_4KPT = [
    (0,1),(1,2),(2,3),(3,0),   # bottom face quad: front-left -> front-right -> rear-right -> rear-left
]


def parse_labels(label_path):
    objects = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            # Detect format: 8-keypoint (29 values) or 4-keypoint (17 values)
            # Expected: class cx cy w h + (8 or 4) keypoints × 3 values (px py vis)
            if len(parts) == 29:  # 8-keypoint format with visibility
                num_keypoints = 8
                keypoint_data = list(map(float, parts[5:29]))
            elif len(parts) == 21:  # 8-keypoint format without visibility (legacy)
                num_keypoints = 8
                keypoint_data = list(map(float, parts[5:21]))
                # Extend to include placeholder visibility values
                keypoint_data_with_vis = []
                for i in range(0, len(keypoint_data), 2):
                    keypoint_data_with_vis.extend([keypoint_data[i], keypoint_data[i+1], 2])
                keypoint_data = keypoint_data_with_vis
            elif len(parts) == 17:  # 4-keypoint format with visibility
                num_keypoints = 4
                keypoint_data = list(map(float, parts[5:17]))
            elif len(parts) == 13:  # 4-keypoint format without visibility (legacy)
                num_keypoints = 4
                keypoint_data = list(map(float, parts[5:13]))
                # Extend to include placeholder visibility values
                keypoint_data_with_vis = []
                for i in range(0, len(keypoint_data), 2):
                    keypoint_data_with_vis.extend([keypoint_data[i], keypoint_data[i+1], 2])
                keypoint_data = keypoint_data_with_vis
            else:
                continue
            
            # Reshape to (num_keypoints, 3) for [x, y, visibility]
            corners_data = np.array(keypoint_data).reshape(num_keypoints, 3)
            
            obj = {
                "cls":  int(parts[0]),
                "cx":   float(parts[1]),
                "cy":   float(parts[2]),
                "w":    float(parts[3]),
                "h":    float(parts[4]),
                "corners": corners_data[:, :2],  # (num_keypoints, 2) for x,y coordinates
                "visibility": corners_data[:, 2].astype(int),  # (num_keypoints,) for visibility
                "num_keypoints": num_keypoints,
            }
            objects.append(obj)
    return objects


def draw(image_path, label_path, output_path=None):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    H, W = img.shape[:2]

    objects = parse_labels(label_path)
    
    # Detect format from first object
    if objects:
        num_kpts = objects[0]["num_keypoints"]
        print(f"Detected {num_kpts}-keypoint format")

    for obj in objects:
        cls_name = CLASS_NAMES.get(obj["cls"], str(obj["cls"]))

        # ── 2D box (green) ───────────────────────────────────────────────────
        cx_px = int(obj["cx"] * W)
        cy_px = int(obj["cy"] * H)
        w_px  = int(obj["w"]  * W)
        h_px  = int(obj["h"]  * H)
        x1 = cx_px - w_px // 2
        y1 = cy_px - h_px // 2
        x2 = cx_px + w_px // 2
        y2 = cy_px + h_px // 2
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # ── Class label (white text) ─────────────────────────────────────────
        cv2.putText(img, cls_name, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # ── 3D/2D box edges (blue) ──────────────────────────────────────────
        # Choose edge set based on number of keypoints
        box_edges = BOX_EDGES_8KPT if obj["num_keypoints"] == 8 else BOX_EDGES_4KPT
        
        for i, j in box_edges:
            # Skip if indices are out of bounds
            if i >= obj["num_keypoints"] or j >= obj["num_keypoints"]:
                continue
            ui, vi = obj["corners"][i]
            uj, vj = obj["corners"][j]
            # skip edges where either corner was marked invalid (-1)
            if ui < 0 or vi < 0 or uj < 0 or vj < 0:
                continue
            p1 = (int(ui * W), int(vi * H))
            p2 = (int(uj * W), int(vj * H))
            cv2.line(img, p1, p2, (255, 100, 0), 2)

        # ── Keypoint labels with visibility ─────────────────────────────────
        vis_names = {0: "not_visible", 1: "occluded", 2: "visible"}
        for k in range(obj["num_keypoints"]):
            uk, vk = obj["corners"][k]
            # skip invalid keypoints
            if uk < 0 or vk < 0:
                continue
            px = int(uk * W)
            py = int(vk * H)
            # Draw a small circle at the keypoint
            cv2.circle(img, (px, py), 3, (0, 255, 255), -1)
            # Get visibility value
            vis = obj["visibility"][k]
            vis_label = vis_names.get(vis, str(vis))
            # Draw the label with keypoint index and visibility
            cv2.putText(img, f"k{k}_{vis_label}", (px + 5, py - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    if output_path:
        # If output_path is a directory, generate a filename based on the image
        if os.path.isdir(output_path):
            image_filename = os.path.basename(image_path)
            # Replace extension with .jpg for the output
            output_filename = os.path.splitext(image_filename)[0] + "_viz.jpg"
            output_path = os.path.join(output_path, output_filename)
        
        cv2.imwrite(output_path, img)
        print(f"Saved to {output_path}")
    else:
        cv2.imshow("YOLO Pose Visualiser", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label",  required=True)
    parser.add_argument("--image",  required=True)
    parser.add_argument("--output", default=None,
                        help="Optional: save result instead of displaying")
    args = parser.parse_args()

    draw(args.image, args.label, args.output)