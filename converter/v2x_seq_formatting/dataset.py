import os
import json
import random
import numpy as np
from pathlib import Path
from PIL import Image

# Import configurations
from v2x_seq_formatting.config_v2x_seq import (
    V2X_SEQ_ROOT, INFRA_BASE_DIR, VEHICLE_BASE_DIR,
    SEED, TRAIN_RATIO, VAL_RATIO, TEST_RATIO
)

# Import pose calculations
from v2x_seq_formatting.pose import (
    get_class_id, compute_3d_box_corners, project_to_image
)

class V2XSeqDatasetBuilder:
    def __init__(self):
        self.remote_dataset_root = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/V2X-Seq"
        self.local_dataset_root = str(V2X_SEQ_ROOT).replace("\\", "/")

    def _process_split_data(self, base_dir, out_f, mode, train_r=TRAIN_RATIO, val_r=VAL_RATIO):
        info_json = base_dir / "data_info.json"
        pcd_dir = base_dir / "velodyne"
        label_dir = base_dir / "label" / "camera"
        
        mode_long = "infrastructure" if mode == "infra" else "vehicle"
        
        img_candidates = [
            V2X_SEQ_ROOT / "extracted" / f"V2X-Seq-SPD-{mode_long}-side-image",
            base_dir / "image" / f"V2X-Seq-SPD-{mode_long}-side-image",
            base_dir / "image"
        ]
        
        image_dir = None
        for cand in img_candidates:
            if cand.exists():
                files = os.listdir(cand)
                if any(f.endswith('.jpg') or f.endswith('.png') for f in files):
                    image_dir = cand
                    break
        if image_dir is None:
            image_dir = base_dir / "image"

        if mode == "infra":
            extrinsic_dir = base_dir / "calib" / "virtuallidar_to_camera"
            lidar_label_dir = base_dir / "label" / "virtuallidar"
        else:
            extrinsic_dir = base_dir / "calib" / "lidar_to_camera"
            lidar_label_dir = base_dir / "label" / "lidar"

        intrinsic_dir = base_dir / "calib" / "camera_intrinsic"

        if not info_json.exists():
            print(f"Error: {info_json} not found.")
            return

        with open(info_json, 'r', encoding='utf-8') as f:
            data_info = json.load(f)

        existing_images = set(os.listdir(image_dir)) if image_dir.exists() else set()
        existing_labels = set(os.listdir(label_dir)) if label_dir.exists() else set()
        existing_intrinsics = set(os.listdir(intrinsic_dir)) if intrinsic_dir.exists() else set()
        existing_extrinsics = set(os.listdir(extrinsic_dir)) if extrinsic_dir.exists() else set()

        valid_frames = []
        for item in data_info:
            frame_id = item['frame_id']
            img_name = f"{frame_id}.jpg"
            lbl_name = f"{frame_id}.json"
            calib_name = f"{frame_id}.json"

            if not (img_name in existing_images and lbl_name in existing_labels and calib_name in existing_intrinsics and calib_name in existing_extrinsics):
                continue

            lbl_path = label_dir / lbl_name
            with open(lbl_path, 'r', encoding='utf-8') as f:
                labels = json.load(f)
            has_barrowlist = any(obj.get('type') == 'Barrowlist' for obj in labels)
            if has_barrowlist:
                continue

            valid_frames.append(item)

        random.seed(SEED)
        random.shuffle(valid_frames)

        num_frames = len(valid_frames)
        train_end = int(num_frames * train_r)
        val_end = train_end + int(num_frames * val_r)

        frame_splits = {}
        for idx, item in enumerate(valid_frames):
            frame_id = item['frame_id']
            if idx < train_end:
                frame_splits[frame_id] = "train"
            elif idx < val_end:
                frame_splits[frame_id] = "val"
            else:
                frame_splits[frame_id] = "test"

        for item in valid_frames:
            frame_id = item['frame_id']
            split = frame_splits[frame_id]

            img_path = image_dir / f"{frame_id}.jpg"
            lbl_path = label_dir / f"{frame_id}.json"
            intrinsic_path = intrinsic_dir / f"{frame_id}.json"
            extrinsic_path = extrinsic_dir / f"{frame_id}.json"
            lidar_lbl_path = lidar_label_dir / f"{frame_id}.json"

            with Image.open(img_path) as img:
                img_w, img_h = img.size

            with open(intrinsic_path, 'r') as f:
                intrinsic_data = json.load(f)
                K = np.array(intrinsic_data['cam_K']).reshape(3, 3)

            with open(extrinsic_path, 'r') as f:
                extrinsic_data = json.load(f)
                rot = np.array(extrinsic_data['rotation'])
                trans = np.array(extrinsic_data['translation']).reshape(3, 1)
                extrinsic = np.vstack([np.hstack([rot, trans]), [0, 0, 0, 1]])

            with open(lbl_path, 'r', encoding='utf-8') as f:
                labels = json.load(f)
                
            lidar_labels_list = []
            if lidar_lbl_path.exists():
                with open(lidar_lbl_path, 'r', encoding='utf-8') as f:
                    lidar_labels_list = json.load(f)

            poses = []
            for obj in labels:
                obj_type = obj.get("type", "Unknown")
                dim = obj.get("3d_dimensions")
                loc = obj.get("3d_location")
                yaw = obj.get("rotation")
                box_2d = obj.get("2d_box")

                if not (dim and loc and yaw is not None and box_2d):
                    continue

                l, w, h = dim['l'], dim['w'], dim['h']
                class_id = get_class_id(obj_type, l)
                if class_id is None:
                    continue

                xmin = float(box_2d['xmin'])
                ymin = float(box_2d['ymin'])
                xmax = float(box_2d['xmax'])
                ymax = float(box_2d['ymax'])

                width = xmax - xmin
                height = ymax - ymin
                x_center = xmin + width / 2.0
                y_center = ymin + height / 2.0

                CX = round(min(max(x_center / img_w, 0.0), 1.0), 6)
                CY = round(min(max(y_center / img_h, 0.0), 1.0), 6)
                W = round(min(max(width / img_w, 0.0), 1.0), 6)
                H = round(min(max(height / img_h, 0.0), 1.0), 6)

                center = [loc['x'], loc['y'], loc['z']]
                dimensions = [l, w, h]

                corners_3d = compute_3d_box_corners(center, dimensions, yaw)
                bottom_corners = corners_3d[4:8, :]

                corners_2d, mask = project_to_image(bottom_corners, K, extrinsic)

                bottom_corners_hom = np.hstack([bottom_corners, np.ones((4, 1))])
                bottom_corners_cam = np.dot(extrinsic, bottom_corners_hom.T).T[:, :3]
                depths = bottom_corners_cam[:, 2]

                # ==========================================
                # EXACT CUSTOM VISUALIZER REORDERING LOGIC
                # ==========================================
                is_flipped = False
                yaw_lidar = None
                
                min_dist = float('inf')
                for v_obj in lidar_labels_list:
                    v_loc = v_obj.get("3d_location")
                    if v_loc:
                        dist = (v_loc['x'] - loc['x'])**2 + (v_loc['y'] - loc['y'])**2
                        if dist < min_dist:
                            min_dist = dist
                            yaw_lidar = v_obj.get("rotation")

                if yaw_lidar is not None and min_dist < 25.0: 
                    rot_diff = abs(yaw - yaw_lidar)
                    rot_diff = rot_diff % (2*np.pi)
                    if rot_diff > np.pi:
                        rot_diff = 2*np.pi - rot_diff
                    if rot_diff > np.pi / 2:
                        is_flipped = True
                            
                if is_flipped:
                    reorder_idx = [2, 3, 0, 1]
                else:
                    reorder_idx = [0, 1, 2, 3]
                    
                corners_2d = corners_2d[reorder_idx]
                mask = mask[reorder_idx]
                depths = depths[reorder_idx]
                # ==========================================

                R_ext = extrinsic[:3, :3]
                V_heading = np.dot(R_ext, np.array([np.cos(yaw), np.sin(yaw), 0.0]))
                center_hom = np.array([center[0], center[1], center[2], 1.0])
                center_cam = np.dot(extrinsic, center_hom)[:3]

                V_heading_xz = np.array([V_heading[0], V_heading[2]])
                V_ray_xz = np.array([center_cam[0], center_cam[2]])

                norm_h = np.linalg.norm(V_heading_xz)
                norm_r = np.linalg.norm(V_ray_xz)

                is_head_on = False
                if norm_h > 1e-6 and norm_r > 1e-6:
                    V_heading_xz /= norm_h
                    V_ray_xz /= norm_r
                    sin_theta = np.abs(V_heading_xz[0] * V_ray_xz[1] - V_heading_xz[1] * V_ray_xz[0])
                    if sin_theta < np.sin(np.radians(15.0)):
                        is_head_on = True

                visibilities = [0, 0, 0, 0]
                inside_mask = []
                for idx in range(4):
                    px, py = corners_2d[idx]
                    in_front = mask[idx]
                    inside = in_front and (0 <= px < img_w) and (0 <= py < img_h)
                    inside_mask.append(inside)
                    if not inside:
                        visibilities[idx] = 0

                if is_head_on:
                    sorted_idxs = np.argsort(depths)
                    closest_idxs = sorted_idxs[:2]
                    furthest_idxs = sorted_idxs[2:]
                    for idx in closest_idxs:
                        if inside_mask[idx]:
                            visibilities[idx] = 2
                    for idx in furthest_idxs:
                        if inside_mask[idx]:
                            visibilities[idx] = 1
                else:
                    y_coords = corners_2d[:, 1]
                    hidden_idx = np.argmin(y_coords)
                    for idx in range(4):
                        if inside_mask[idx]:
                            if idx == hidden_idx:
                                visibilities[idx] = 1
                            else:
                                visibilities[idx] = 2

                pose_entry = [class_id, CX, CY, W, H]
                for idx in range(4):
                    v = visibilities[idx]
                    if v > 0:
                        k_x = round(min(max(corners_2d[idx, 0] / img_w, 0.0), 1.0), 6)
                        k_y = round(min(max(corners_2d[idx, 1] / img_h, 0.0), 1.0), 6)
                    else:
                        k_x, k_y = 0.0, 0.0
                    pose_entry.extend([k_x, k_y, v])
                poses.append(pose_entry)

            local_abs_path = str(img_path.absolute()).replace("\\", "/")
            remote_abs_path = local_abs_path.replace(self.local_dataset_root, self.remote_dataset_root)

            image_record = {
                "type": "image",
                "file": remote_abs_path,
                "width": img_w,
                "height": img_h,
                "split": split,
                "annotations": {
                    "pose": poses
                }
            }
            out_f.write(json.dumps(image_record) + "\n")

    def write_dataset_infra(self, out_f):
        self._process_split_data(INFRA_BASE_DIR, out_f, "infra")

    def write_dataset_car(self, out_f):
        self._process_split_data(VEHICLE_BASE_DIR, out_f, "car", train_r=0.8, val_r=0.2)