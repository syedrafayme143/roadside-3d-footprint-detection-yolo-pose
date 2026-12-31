from pathlib import Path
from zod import ZodFrame, ObjectAnnotation, ZodFrames
from zod.constants import AnnotationProject, Camera, Anonymization
from typing import List
from zod_formatting.config_zod import CLASS_WHITELIST, PROCESSING_DATASET_ROOT, VERSION
from config import BIG_DATASET_ROOT
from tqdm import tqdm
import zod.constants as constants
import os
import json
from zod.data_classes.box import Box2D, Box3D
from zod.utils.geometry import get_points_in_camera_fov

import numpy as np
import cv2


class ZODDatasetBuilder:
    def __init__(self):
        self.processing_dataset_root = Path(PROCESSING_DATASET_ROOT)
        self.big_dataset_root = Path(BIG_DATASET_ROOT)

        for imlab in ['images', 'labels']:
            for tval in ['train', 'val']:
                path = self.big_dataset_root / imlab / tval
                if not path.exists():
                    path.mkdir(parents=True, exist_ok=True)

    def write_dataset(self, out_f):
        zod_frames = ZodFrames(self.processing_dataset_root.parent, version=VERSION)

        for split in [constants.TRAIN, constants.VAL]:
            frame_ids = list(zod_frames.get_split(split))
            for frame_id in tqdm(frame_ids, desc=f"{split}"):
                frame = zod_frames[frame_id]
                out_f.write(json.dumps(self.build_image_record(frame, split)))
                out_f.write("\n")

    def extract_configs(self, frame):
        calibration = frame.calibration
        cam = calibration.cameras[Camera.FRONT]

        K = cam.intrinsics[:, :3]
        D = cam.distortion

        return calibration, K, D

    def undistort_image(self, frame, K, D):
        img = frame.get_image(Anonymization.DNAT)

        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K,
            D,
            np.eye(3),
            K,
            img.shape[1::-1],
            cv2.CV_16SC2
        )

        return cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)

    def build_image_record(self, frame: ZodFrame, split):
        frame_info = frame.info.camera_frames['front_dnat'][0]
        width = frame_info.width
        height = frame_info.height

        path = Path(frame_info.filepath)
        undist_path = path.parent / f'undist_{path.name}'

        calibration, K, D = self.extract_configs(frame)

        if not undist_path.exists():
            undist_img = self.undistort_image(frame, K, D)
            cv2.imwrite(str(undist_path), undist_img, [cv2.IMWRITE_JPEG_QUALITY, 85])

        link = self.big_dataset_root / "images" / split / str(undist_path.name)

        if not link.exists():
            os.symlink(str(undist_path), str(link))

        return {
            'type': 'image',
            'file': str(link),
            'width': width,
            'height': height,
            'split': split,
            'annotations': self.get_annotations(frame, calibration, K, D, width, height),
        }

    def get_annotations(self, frame: ZodFrame, calibration, K, D, width, height):
        poses = []

        annotations: List[ObjectAnnotation] = frame.get_annotation(AnnotationProject.OBJECT_DETECTION)

        for annotation in annotations:
            pose_class = CLASS_WHITELIST.get(annotation.subclass)
            if pose_class is None:
                continue

            box2d = annotation.box2d
            box3d = annotation.box3d

            if box3d is None:
                continue

            pose = self.extract_pose(
                pose_class,
                box2d,
                box3d,
                calibration,
                K,
                D,
                width,
                height
            )

            if pose is None:
                continue

            poses.append(pose)

        return {'pose': poses}

    def extract_pose(
        self,
        pose_class,
        box2d: Box2D,
        box3d: Box3D,
        calibration,
        K,
        D,
        width,
        height
    ):
        box3d.convert_to(Camera.FRONT, calibration)

        visibility = self.assign_visibility(box3d, calibration)

        points = box3d.project_into_camera(calibration)

        # 0 center
        # 1 RR
        # 2 FR
        # 3 FL
        # 4 RL
        BOTTOM_IDX = [3, 2, 1, 4]
        corners_im = points[BOTTOM_IDX]

        # undistort 3D box points (image plane)
        pts3d = np.array(corners_im, dtype=np.float32).reshape(-1, 1, 2)
        undistorted_pts3d = cv2.fisheye.undistortPoints(
            pts3d, K, D, P=K
        ).reshape(-1, 2)

        # undistort 2D bbox
        pts2d = np.array(box2d.xyxy, dtype=np.float32)

        mins = np.array([0, 0, 0, 0], dtype=np.float32)
        maxs = np.array([width, height, width, height], dtype=np.float32)

        pts2d = np.clip(pts2d, mins, maxs).reshape(-1, 1, 2)

        undistorted_pts2d = cv2.fisheye.undistortPoints(
            pts2d, K, D, P=K
        ).reshape(-1, 2)

        x1, y1 = undistorted_pts2d[0]
        x2, y2 = undistorted_pts2d[1]

        if (
            max(x1, x2) <= 0 or
            min(x1, x2) >= width or
            max(y1, y2) <= 0 or
            min(y1, y2) >= height
        ):
            return None

        ACCURACY = 6
        x1 = self.clamp(x1, 0, width)
        x2 = self.clamp(x2, 0, width)
        y1 = self.clamp(y1, 0, height)
        y2 = self.clamp(y2, 0, height)

        result = [
            pose_class,
            round(((x1 + x2) / 2) / width, ACCURACY),
            round(((y1 + y2) / 2) / height, ACCURACY),
            round(abs(x2 - x1) / width, ACCURACY),
            round(abs(y2 - y1) / height, ACCURACY),
        ]

        # normalize + attach visibility
        norm_points = [
            (p[0] / width, p[1] / height)
            for p in undistorted_pts3d
        ]

        for i, (x, y) in enumerate(norm_points):
            v = visibility[i]
            if x < 0 or y < 0 or x > 1 or y > 1:
                v = 0
                x = self.clamp(x, 0, 1)
                y = self.clamp(y, 0, 1)

            result.extend([round(x, ACCURACY), round(y, ACCURACY), int(v)])

        return result
    
    def clamp(self, x, min_val, max_val):
        return max(min_val, min(x, max_val))
    
    def assign_visibility(self, box3d: Box3D, calibration):
        # rr fr fl rl
        corners = box3d.corners.copy()

        BOTTOM_IDX = [2, 1, 0, 3]
        bottom = corners[:4][BOTTOM_IDX]

        z = bottom[:, 2]

        order = np.argsort(z)  # near → far

        labels = np.full(4, 2, dtype=int)

        labels[order[-1]] = 1

        fov = calibration.cameras[Camera.FRONT].field_of_view
        _, mask = get_points_in_camera_fov(fov, corners)
        mask = mask[BOTTOM_IDX]

        labels[~mask] = 0

        return labels