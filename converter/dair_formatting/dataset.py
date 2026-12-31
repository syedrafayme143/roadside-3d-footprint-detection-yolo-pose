import json
import os
import random
from pathlib import Path
from tqdm import tqdm

from dair_formatting.config_dair import (
    INFRA_ROOT, INFRA_IMAGE_DIR,
    VEHICLE_ROOT, VEHICLE_IMAGE_DIR,
    VEHICLE_IMAGE_WIDTH, VEHICLE_IMAGE_HEIGHT,
    CLASS_MAP, TRAIN_RATIO, VAL_RATIO, SEED, MAX_POSES,
    NDJSON_DIR,
)
from dair_formatting.pose import extract_pose

NDJSON_PATH = Path(NDJSON_DIR)


def _assign_splits(n: int) -> list:
    """Return a list of n split labels at 80 / 10 / 10."""
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    return ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)


class DAIRInfraBuilder:
    """
    Converts the FULL infrastructure-side DAIR-V2X dataset to NDJSON.

    Uses every frame in infrastructure-side/label/camera/ for which the
    corresponding image and both calibration files exist on disk.
    Symlinks images into  ndjsonFiles/dair-v2x/images/{split}/
    so Ultralytics local-mode can find them via the "path" header field.
    Frames are randomly shuffled (SEED=42) then split 80 / 10 / 10.
    """

    # Prefix avoids filename collision with vehicle-side (both use 6-digit IDs)
    PREFIX = "dair_infra_"

    def __init__(self):
        self.infra_root = Path(INFRA_ROOT)
        self.image_dir  = Path(INFRA_IMAGE_DIR)
        for split in ("train", "val", "test"):
            (NDJSON_PATH / "images" / split).mkdir(parents=True, exist_ok=True)
            (NDJSON_PATH / "labels" / split).mkdir(parents=True, exist_ok=True)

    def _load_json(self, path):
        with open(path) as f:
            return json.load(f)

    def _collect_frames(self) -> list:
        label_dir = self.infra_root / "label" / "camera"
        frames = []
        for lp in sorted(label_dir.glob("*.json")):
            fid = lp.stem
            if not (self.image_dir / f"{fid}.jpg").exists():
                continue
            if not (self.infra_root / "calib" / "camera_intrinsic" / f"{fid}.json").exists():
                continue
            if not (self.infra_root / "calib" / "virtuallidar_to_camera" / f"{fid}.json").exists():
                continue
            frames.append(fid)
        return frames

    def write_dataset(self, out_f):
        frames = self._collect_frames()
        rng = random.Random(SEED)
        rng.shuffle(frames)
        splits = _assign_splits(len(frames))

        n_images = n_poses = 0
        for fid, split in tqdm(zip(frames, splits), total=len(frames), desc="dair-infra"):
            record = self._build_record(fid, split)
            if record is None:
                continue
            out_f.write(json.dumps(record) + "\n")
            n_images += 1
            n_poses  += len(record["annotations"]["pose"])

        print(f"  infra-side: {n_images} images, {n_poses} pose annotations")

    def _build_record(self, frame_id: str, split: str):
        src_img  = self.image_dir / f"{frame_id}.jpg"
        link_name = f"{self.PREFIX}{frame_id}.jpg"
        link      = NDJSON_PATH / "images" / split / link_name

        if not link.exists():
            os.symlink(str(src_img.resolve()), str(link))

        calib_k  = self._load_json(
            self.infra_root / "calib" / "camera_intrinsic" / f"{frame_id}.json"
        )
        calib_e  = self._load_json(
            self.infra_root / "calib" / "virtuallidar_to_camera" / f"{frame_id}.json"
        )
        width    = calib_k["width"]
        height   = calib_k["height"]
        annots   = self._get_annotations(frame_id, calib_k, calib_e, width, height)

        if not annots["pose"]:
            return None

        return {
            "type":        "image",
            "file":        str(link),     # absolute path to the symlink inside images/{split}/
            "width":       width,
            "height":      height,
            "split":       split,
            "annotations": annots,
        }

    def _get_annotations(self, frame_id, calib_k, calib_e, width, height):
        labels = self._load_json(self.infra_root / "label" / "camera" / f"{frame_id}.json")
        poses  = []
        for label in labels:
            if len(poses) >= MAX_POSES:
                break
            cls = CLASS_MAP.get(label["type"])
            if cls is None:
                continue
            poses.append(extract_pose(cls, label, calib_k, calib_e, width, height))
        return {"pose": poses}


class DAIRVehicleBuilder:
    """
    Converts the FULL vehicle-side DAIR-V2X dataset to NDJSON.

    Vehicle-side camera_intrinsic JSONs have no width/height fields; image
    dimensions are taken from config constants (all frames are 1920×1080).
    """

    PREFIX = "dair_vehicle_"

    def __init__(self):
        self.vehicle_root = Path(VEHICLE_ROOT)
        self.image_dir    = Path(VEHICLE_IMAGE_DIR)
        for split in ("train", "val", "test"):
            (NDJSON_PATH / "images" / split).mkdir(parents=True, exist_ok=True)
            (NDJSON_PATH / "labels" / split).mkdir(parents=True, exist_ok=True)

    def _load_json(self, path):
        with open(path) as f:
            return json.load(f)

    def _collect_frames(self) -> list:
        label_dir = self.vehicle_root / "label" / "camera"
        frames = []
        for lp in sorted(label_dir.glob("*.json")):
            fid = lp.stem
            if not (self.image_dir / f"{fid}.jpg").exists():
                continue
            if not (self.vehicle_root / "calib" / "camera_intrinsic" / f"{fid}.json").exists():
                continue
            if not (self.vehicle_root / "calib" / "lidar_to_camera" / f"{fid}.json").exists():
                continue
            frames.append(fid)
        return frames

    def write_dataset(self, out_f):
        frames = self._collect_frames()
        rng = random.Random(SEED)
        rng.shuffle(frames)
        splits = _assign_splits(len(frames))

        n_images = n_poses = 0
        for fid, split in tqdm(zip(frames, splits), total=len(frames), desc="dair-vehicle"):
            record = self._build_record(fid, split)
            if record is None:
                continue
            out_f.write(json.dumps(record) + "\n")
            n_images += 1
            n_poses  += len(record["annotations"]["pose"])

        print(f"  vehicle-side: {n_images} images, {n_poses} pose annotations")

    def _build_record(self, frame_id: str, split: str):
        src_img   = self.image_dir / f"{frame_id}.jpg"
        link_name = f"{self.PREFIX}{frame_id}.jpg"
        link      = NDJSON_PATH / "images" / split / link_name

        if not link.exists():
            os.symlink(str(src_img.resolve()), str(link))

        calib_k  = self._load_json(
            self.vehicle_root / "calib" / "camera_intrinsic" / f"{frame_id}.json"
        )
        calib_e  = self._load_json(
            self.vehicle_root / "calib" / "lidar_to_camera" / f"{frame_id}.json"
        )
        width    = VEHICLE_IMAGE_WIDTH
        height   = VEHICLE_IMAGE_HEIGHT
        annots   = self._get_annotations(frame_id, calib_k, calib_e, width, height)

        if not annots["pose"]:
            return None

        return {
            "type":        "image",
            "file":        str(link),     # absolute path to the symlink inside images/{split}/
            "width":       width,
            "height":      height,
            "split":       split,
            "annotations": annots,
        }

    def _get_annotations(self, frame_id, calib_k, calib_e, width, height):
        labels = self._load_json(self.vehicle_root / "label" / "camera" / f"{frame_id}.json")
        poses  = []
        for label in labels:
            if len(poses) >= MAX_POSES:
                break
            cls = CLASS_MAP.get(label["type"])
            if cls is None:
                continue
            poses.append(extract_pose(cls, label, calib_k, calib_e, width, height))
        return {"pose": poses}
