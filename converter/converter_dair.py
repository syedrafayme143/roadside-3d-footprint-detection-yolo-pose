"""
Standalone converter: DAIR-V2X → NDJSON for YOLO-Pose training.

Writes to  <project_root>/dair_dataset/
  images/train/  images/val/   (symlinks to source images)
  labels/train/  labels/val/   (empty dirs, annotations live in the NDJSON)
  yolopose_3d_dair.ndjson      (header + one JSON line per image)

Run from this directory with the `ultra` conda environment:
    cd converter/
    python converter_dair.py
"""

import json
import os
from pathlib import Path
from tqdm import tqdm

from dair_formatting.config_dair import (
    COOPERATIVE_ROOT, INFRA_ROOT, IMAGE_DIR, CLASS_WHITELIST, TRAIN_SPLIT,
)
from dair_formatting.pose import extract_pose
from config import MAX_POSES, YOLOPOSE_CLASSES

# ---------------------------------------------------------------------------
# Output location (separate from the shared virtual_dataset/)
# ---------------------------------------------------------------------------
DAIR_DATASET_ROOT = Path(
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/dair_dataset"
)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
def build_dair_header() -> dict:
    return {
        "type": "dataset",
        "task": "pose",
        "name": "DAIR-V2X",
        "description": "DAIR-V2X cooperative infrastructure-side frames",
        "path": str(DAIR_DATASET_ROOT),
        "class_names": YOLOPOSE_CLASSES,
        # 4 keypoints, each with (x, y, visibility)
        "kpt_shape": [4, 3],
        # flip_idx: swaps left↔right corners when the image is horizontally flipped
        "flip_idx": [1, 0, 3, 2],
        "kpt_names": {
            0: ["front_left", "front_right", "rear_right", "rear_left"]
        },
    }


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------
class DAIRStandaloneBuilder:
    """
    Mirrors DAIRDatasetBuilder but writes to DAIR_DATASET_ROOT instead of
    the shared virtual_dataset/, so the DAIR NDJSON is self-contained.
    """

    def __init__(self):
        self.cooperative_root = Path(COOPERATIVE_ROOT)
        self.infra_root = Path(INFRA_ROOT)
        self.image_dir = Path(IMAGE_DIR)
        self.out_root = DAIR_DATASET_ROOT

        for split in ["train", "val"]:
            for kind in ["images", "labels"]:
                (self.out_root / kind / split).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def _load_json(self, path):
        with open(path) as f:
            return json.load(f)

    # ------------------------------------------------------------------
    def _split_frames(self, cooperative_info):
        """Filter to frames that exist on disk, then do a deterministic 80/20 split."""
        valid = [
            e for e in cooperative_info
            if (self.image_dir / Path(e["infrastructure_image_path"]).name).exists()
        ]
        valid.sort(key=lambda e: Path(e["infrastructure_image_path"]).name)
        n_train = int(len(valid) * TRAIN_SPLIT)
        return {"train": valid[:n_train], "val": valid[n_train:]}

    # ------------------------------------------------------------------
    def write_dataset(self, out_f):
        cooperative_info = self._load_json(self.cooperative_root / "data_info.json")
        splits = self._split_frames(cooperative_info)

        total_images = 0
        total_poses = 0

        for split, entries in splits.items():
            for entry in tqdm(entries, desc=f"dair/{split}"):
                record = self._build_image_record(entry, split)
                if record is None:
                    continue
                out_f.write(json.dumps(record))
                out_f.write("\n")
                total_images += 1
                total_poses += len(record["annotations"]["pose"])

        print(f"\nDone: {total_images} images, {total_poses} pose annotations")

    # ------------------------------------------------------------------
    def _build_image_record(self, entry, split):
        img_name = Path(entry["infrastructure_image_path"]).name
        frame_id = img_name.replace(".jpg", "")

        src_img = self.image_dir / img_name

        calib_intrinsic = self._load_json(
            self.infra_root / "calib" / "camera_intrinsic" / f"{frame_id}.json"
        )
        calib_lidar2cam = self._load_json(
            self.infra_root / "calib" / "virtuallidar_to_camera" / f"{frame_id}.json"
        )

        width = calib_intrinsic["width"]
        height = calib_intrinsic["height"]

        # Symlink image into dair_dataset/images/<split>/dair_<name>
        link = self.out_root / "images" / split / f"dair_{img_name}"
        if not link.exists():
            os.symlink(str(src_img.resolve()), str(link))

        annotations = self._get_annotations(
            frame_id, calib_intrinsic, calib_lidar2cam, width, height
        )

        return {
            "type": "image",
            "file": link.name,
            "width": width,
            "height": height,
            "split": split,
            "annotations": annotations,
        }

    # ------------------------------------------------------------------
    def _get_annotations(self, frame_id, calib_intrinsic, calib_lidar2cam, width, height):
        label_path = self.infra_root / "label" / "camera" / f"{frame_id}.json"
        labels = self._load_json(label_path)
        poses = []

        for label in labels:
            if len(poses) >= MAX_POSES:
                break
            pose_class = CLASS_WHITELIST.get(label["type"])
            if pose_class is None:
                continue
            pose = extract_pose(
                pose_class, label, calib_intrinsic, calib_lidar2cam, width, height
            )
            poses.append(pose)

        return {"pose": poses}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    output_file = DAIR_DATASET_ROOT / "yolopose_3d_dair.ndjson"

    print(f"Output → {output_file}")
    builder = DAIRStandaloneBuilder()

    with output_file.open("w") as out_f:
        out_f.write(json.dumps(build_dair_header()))
        out_f.write("\n")
        builder.write_dataset(out_f)

    print(f"\nNDJSON written to: {output_file}")
    print(f"Dataset root:      {DAIR_DATASET_ROOT}")
