from pathlib import Path
from zod import ZodFrame, ObjectAnnotation, ZodFrames
from zod.constants import AnnotationProject, Camera
from typing import List
from zod_formatting.config_zod import CLASS_WHITELIST, PROCESSING_DATASET_ROOT, VERSION, SENSOR_HEIGHT, SAMPLE_SIZE, TRAIN_RATIO, LIDAR_DATASET_ROOT
from config import YOLOPOSE_CLASSES
from tqdm import tqdm
import zod.constants as constants
from zod.data_classes.box import Box3D

import numpy as np


image_sets_dir, labels_dir, points_dir = 'ImageSets', 'labels', 'points'

class ZODLidarBuilder:
    def __init__(self):
        self.processing_dataset_root = Path(PROCESSING_DATASET_ROOT)
        self.lidar_dataset_root = Path(LIDAR_DATASET_ROOT)

        if not self.lidar_dataset_root.exists():
            self.lidar_dataset_root.mkdir(parents=True, exist_ok=True)

        for dirlab in [image_sets_dir, labels_dir, points_dir]:
            path = self.lidar_dataset_root / dirlab
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)

    def write_dataset(self):
        zod_frames = ZodFrames(self.processing_dataset_root.parent, version=VERSION)
        index = 0
        skipped = 0

        for split in [constants.TRAIN, constants.VAL]:
            output_index_file = Path(LIDAR_DATASET_ROOT) / image_sets_dir / f"{split}.txt"
            frame_ids = list(zod_frames.get_split(split))

            with output_index_file.open("w") as split_f:
                for frame_id in tqdm(frame_ids, desc=f"{split}"):
                    if SAMPLE_SIZE is not None:
                        if split == constants.TRAIN and index == SAMPLE_SIZE * TRAIN_RATIO:
                            break
                        elif split == constants.VAL and index == SAMPLE_SIZE:
                            break

                    frame = zod_frames[frame_id]
                    if self.build_frame_records(frame, index):
                        split_f.write(f"zod_{index:06d}")
                        split_f.write("\n")
                        index += 1
                    else:
                        skipped += 1

        print(f"Skipped {skipped} frames")


    def build_frame_records(self, frame: ZodFrame, index):
        fov = frame.calibration.cameras[Camera.FRONT].field_of_view

        points_path = Path(LIDAR_DATASET_ROOT) / points_dir / f"zod_{index:06d}.bin"
        valid = self.write_points(points_path, frame, fov)

        if valid:
            labels_path = Path(LIDAR_DATASET_ROOT) / labels_dir / f"zod_{index:06d}.txt"
            self.write_labels(labels_path, frame)

        return valid

    def write_labels(self, labels_path, frame: ZodFrame):
        annotations: List[ObjectAnnotation] = frame.get_annotation(AnnotationProject.OBJECT_DETECTION)

        with labels_path.open("w") as labels_f:
            for annotation in annotations:
                pose_class = YOLOPOSE_CLASSES.get(CLASS_WHITELIST.get(annotation.subclass))

                if pose_class is None:
                    continue

                box3d = annotation.box3d

                if box3d is None:
                    continue

                pose = self.extract_pose(box3d, pose_class)

                labels_f.write(pose)
                labels_f.write("\n")

    def extract_pose(self, box3d: Box3D, class_name):
        x, y, z = box3d.center
        l, w, h = box3d.size
        yaw, _, _ = box3d.orientation.yaw_pitch_roll

        z = z + SENSOR_HEIGHT - h/2

        return f"{y:.6f} {-1*x:.6f} {z:.6f} {l:.6f} {w:.6f} {h:.6f} {yaw - np.pi / 2:.6f} {class_name}"
    
    def write_points(self, points_path, frame: ZodFrame, fov):
        try:
            lidar_frame = frame.info.get_key_lidar_frame()
            pcd = lidar_frame.read()
        except:
            return False

        lidar_points = pcd.points[:, [1,0,2]]
        lidar_points[:, 1] *= -1
        
        mask = self.get_mask(lidar_points, fov)

        points, intensity = lidar_points[mask], pcd.intensity[mask]

        points[:, 2] += SENSOR_HEIGHT

        data = np.column_stack([
            points.astype(np.float32),
            intensity.astype(np.float32)
        ])

        data.tofile(points_path)

        return True

    def get_mask(self, points, fov):
        horizontal_fov, _ = fov
        h_angles = np.rad2deg(np.arctan2(points[:, 1], points[:, 0]))
        mask = np.logical_and(h_angles > -horizontal_fov / 2, h_angles < horizontal_fov / 2)

        return mask
