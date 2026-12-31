import os
import sys
import json
import random
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from roscenes_formatting.config_roscenes import (
    ROSCENES_VAL_DIR, ALLOWED_SPLITS, SEED, TARGET_IMAGE_COUNT, TRAIN_RATIO, VAL_RATIO
)
from roscenes_formatting.pose import extract_pose
from config import BIG_DATASET_ROOT

# Resolve PosixPath to WindowsPath in case unpickling on Windows environment
import platform
import pathlib
if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath

try:
    import roscenes
except ImportError:
    pass

class RoScenesDatasetBuilder:
    """
    Manages selection, split allocation, and conversion of RoScenes validation images.
    """
    def __init__(self):
        self.val_dir = Path(ROSCENES_VAL_DIR)
        self.big_dataset_root = Path(BIG_DATASET_ROOT)
        
        for split in ["train", "val", "test"]:
            (self.big_dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
            
    def _get_class_id(self, class_name, length=None):
        if not class_name:
            return None
        class_name = class_name.lower()
        if "car" in class_name or "van" in class_name:
            if length is not None and length >= 6.0:
                return 3  # Trucks
            return 0  # car
        elif "pedestrian" in class_name or "person" in class_name:
            return 1  # pedestrian
        elif "bike" in class_name or "cyclist" in class_name or "motorcycle" in class_name or "bicycle" in class_name:
            return 2  # bike
        elif "truck" in class_name:
            return 3  # Trucks
        elif "bus" in class_name:
            return 4  # Buses
        return None

    def _collect_image_metadata(self):
        night_truck_bus = []
        night_mixed = []
        day_truck_bus = []
        
        scene_dirs = [self.val_dir / d for d in ALLOWED_SPLITS
                      if (self.val_dir / d).is_dir() and (self.val_dir / d / "database" / "scene.pkl").exists()]
                      
        for scene_dir in scene_dirs:
            scene = roscenes.load(str(scene_dir))
            is_night = "night" in scene_dir.name.lower()
            
            for clip in scene.clips:
                clip_token = clip.token
                for frame_idx, frame in enumerate(clip):
                    if not hasattr(frame, 'images') or not frame.images:
                        continue
                        
                    for cam in sorted(frame.images.keys()):
                        img_path = frame.images[cam]
                        img_path_str = str(img_path).replace("\\", "/")
                        
                        if not os.path.exists(img_path_str):
                            continue
                            
                        if not (hasattr(frame, 'visibleBoundingBoxes') and cam in frame.visibleBoundingBoxes and
                                hasattr(frame, 'visibleProjected3DBoxes') and cam in frame.visibleProjected3DBoxes and
                                hasattr(frame, 'visibleLabels') and cam in frame.visibleLabels):
                            continue
                            
                        boxes_2d = frame.visibleBoundingBoxes[cam]
                        boxes_3d = frame.visibleProjected3DBoxes[cam]
                        labels = frame.visibleLabels[cam]
                        
                        has_truck_bus = False
                        for i in range(len(boxes_2d)):
                            box_3d = boxes_3d[i]
                            label_val = labels[i]
                            class_name = roscenes.consts.strLabels.get(int(label_val), "unknown") if hasattr(roscenes.consts, 'strLabels') else str(label_val)
                            length = np.linalg.norm(box_3d[4] - box_3d[7]) if len(box_3d) >= 8 else None
                            class_id = self._get_class_id(class_name, length)
                            if class_id in [3, 4]:
                                has_truck_bus = True
                                break
                                
                        meta = {
                            "scene_dir": str(scene_dir.resolve()),
                            "clip_token": clip_token,
                            "frame_idx": frame_idx,
                            "cam": cam,
                            "img_path": img_path_str
                        }
                        
                        if is_night:
                            if has_truck_bus:
                                night_truck_bus.append(meta)
                            else:
                                night_mixed.append(meta)
                        else:
                            if has_truck_bus:
                                day_truck_bus.append(meta)
                                
        random.seed(SEED)
        random.shuffle(day_truck_bus)
        random.shuffle(night_truck_bus)
        random.shuffle(night_mixed)
        
        selected_day = day_truck_bus[:3500]
        selected_night_tb = night_truck_bus[:5200]
        
        night_pool = night_truck_bus[5200:] + night_mixed
        random.shuffle(night_pool)
        selected_night_mixed = night_pool[:1300]
        
        all_selected = selected_day + selected_night_tb + selected_night_mixed
        random.shuffle(all_selected)
        return all_selected

    def write_dataset(self, out_f):
        metadata = self._collect_image_metadata()
        
        n_train = int(len(metadata) * TRAIN_RATIO)
        n_val = int(len(metadata) * VAL_RATIO)
        
        loaded_scenes = {}
        
        for idx, meta in enumerate(tqdm(metadata, desc="roscenes")):
            if idx < n_train:
                split = "train"
            elif idx < n_train + n_val:
                split = "val"
            else:
                split = "test"
                
            scene_dir_str = meta["scene_dir"]
            if scene_dir_str not in loaded_scenes:
                loaded_scenes[scene_dir_str] = roscenes.load(scene_dir_str)
            scene = loaded_scenes[scene_dir_str]
            
            # Find the clip by token
            clip = None
            for c in scene.clips:
                if c.token == meta["clip_token"]:
                    clip = c
                    break
            if clip is None:
                continue
                
            frame = clip[meta["frame_idx"]]
            cam = meta["cam"]
            
            src_img = Path(meta["img_path"])
            if not src_img.exists():
                continue
                
            # Create collision-free symlink name
            scene_name = Path(scene_dir_str).name
            clean_split = scene_name.split("_split_")[0]
            img_name = src_img.name
            unique_name = f"{clean_split}_{meta['clip_token']}_{cam}_{img_name}"
            
            # Create symlink in virtual_dataset directory
            link = self.big_dataset_root / "images" / split / f"roscenes_{unique_name}"
            if not link.exists():
                os.symlink(str(src_img.resolve()), str(link))
                
            with Image.open(src_img) as img:
                img_w, img_h = img.size
                
            boxes_2d = frame.visibleBoundingBoxes[cam]
            boxes_3d = frame.visibleProjected3DBoxes[cam]
            labels = frame.visibleLabels[cam]
            intrinsics = frame.intrinsics[cam]
            
            poses = []
            for i in range(len(boxes_2d)):
                box_2d = boxes_2d[i]
                box_3d = boxes_3d[i]
                label_val = labels[i]
                
                class_name = roscenes.consts.strLabels.get(int(label_val), "unknown") if hasattr(roscenes.consts, 'strLabels') else str(label_val)
                length = np.linalg.norm(box_3d[4] - box_3d[7]) if len(box_3d) >= 8 else None
                class_id = self._get_class_id(class_name, length)
                
                if class_id is None:
                    continue
                    
                pose = extract_pose(class_id, box_2d, box_3d, intrinsics, img_w, img_h)
                                # Swaps K0 with K1, and K2 with K3!
                poses.append(pose)

                
            record = {
                "type": "image",
                "file": link.name,
                "width": img_w,
                "height": img_h,
                "split": split,
                "annotations": {"pose": poses}
            }
            out_f.write(json.dumps(record))
            out_f.write("\n")