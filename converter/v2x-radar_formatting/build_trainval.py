"""
  1. Discovers all image/label pairs in the V2X-Radar dataset.
  2. Splits them 80 % train / 20 % val (deterministic, seed-based).
  3. Creates symlinks under the experiment virtual_dataset tree.
  4. Writes the NDJSON file at the configured output path.
"""

import json
import os
import random
from pathlib import Path

from config import DATASET_ROOT, YOLOPOSE_CLASSES
from header_builder import build_dataset_header

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
LABELS_ROOT = Path(
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector"
    "/convertedDatasets/V2X-Radar/labels-yolopose4kpt"
)
IMAGES_ROOT = Path(DATASET_ROOT)

EXPERIMENT_ROOT = Path(
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector"
    "/Experiments/g2-experiment"
)
VIRTUAL_IMAGES_TRAIN = EXPERIMENT_ROOT / "virtual_dataset" / "images" / "train"
VIRTUAL_IMAGES_VAL   = EXPERIMENT_ROOT / "virtual_dataset" / "images" / "val"
NDJSON_OUT           = EXPERIMENT_ROOT / "yolopose_3d.ndjson"

# Image resolution (all V2X-Radar frames share the same resolution)
IMAGE_WIDTH  = 1920
IMAGE_HEIGHT = 1080

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
INVERSE_CLASSES = {v: k for k, v in YOLOPOSE_CLASSES.items()}


def parse_label_file(label_path: Path) -> list[list]:
    """
    Parse a YOLO-pose label file with 4 keypoints (with visibility flags).

    Each line:  class cx cy w h  px0 py0 vis0  px1 py1 vis1  px2 py2 vis2  px3 py3 vis3
    Returns a list of annotation rows, each a flat list of 17 numbers:
        [class, cx, cy, w, h, px0, py0, vis0, px1, py1, vis1, px2, py2, vis2, px3, py3, vis3]
    """
    annotations = []
    with open(label_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 17:
                raise ValueError(
                    f"Expected 17 values per line, got {len(parts)} in {label_path}: {line!r}"
                )
            row = [int(parts[0])] + [float(v) for v in parts[1:]]
            annotations.append(row)
    return annotations


def make_symlink(src: Path, dst: Path) -> None:
    """Create a symlink dst -> src, replacing any existing symlink/file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # 1. Collect all samples that have both an image and a label
    label_files = sorted(LABELS_ROOT.glob("*.txt"))
    samples = []
    missing_images = []

    for lf in label_files:
        img = IMAGES_ROOT / (lf.stem + ".jpg")
        if not img.exists():
            missing_images.append(img)
            continue
        samples.append((img, lf))

    if missing_images:
        print(f"[WARN] {len(missing_images)} label(s) have no matching image — skipped.")

    if not samples:
        raise RuntimeError("No valid image/label pairs found. Check IMAGES_ROOT and LABELS_ROOT.")

    print(f"[INFO] Found {len(samples)} valid image/label pairs.")

    # 2. Deterministic 80/20 split
    rng = random.Random(RANDOM_SEED)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    split_at   = int(len(indices) * TRAIN_RATIO)
    train_idx  = set(indices[:split_at])

    # 3. Create symlinks for both images and labels
    VIRTUAL_IMAGES_TRAIN.mkdir(parents=True, exist_ok=True)
    VIRTUAL_IMAGES_VAL.mkdir(parents=True, exist_ok=True)
    VIRTUAL_LABELS_TRAIN = EXPERIMENT_ROOT / "virtual_dataset" / "labels" / "train"
    VIRTUAL_LABELS_VAL   = EXPERIMENT_ROOT / "virtual_dataset" / "labels" / "val"
    VIRTUAL_LABELS_TRAIN.mkdir(parents=True, exist_ok=True)
    VIRTUAL_LABELS_VAL.mkdir(parents=True, exist_ok=True)

    split_map: dict[int, str] = {}
    for i, (img, lbl) in enumerate(samples):
        split = "train" if i in train_idx else "val"
        split_map[i] = split
        img_dst_dir = VIRTUAL_IMAGES_TRAIN if split == "train" else VIRTUAL_IMAGES_VAL
        lbl_dst_dir = VIRTUAL_LABELS_TRAIN if split == "train" else VIRTUAL_LABELS_VAL
        make_symlink(img.resolve(), img_dst_dir / img.name)
        make_symlink(lbl.resolve(), lbl_dst_dir / lbl.name)

    train_count = sum(1 for s in split_map.values() if s == "train")
    val_count   = len(split_map) - train_count
    print(f"[INFO] Symlinks created — train: {train_count}, val: {val_count}")

    # 4. Build NDJSON
    NDJSON_OUT.parent.mkdir(parents=True, exist_ok=True)

    header = build_dataset_header()

    with open(NDJSON_OUT, "w") as out:
        # --- Header line ---
        header_line = {
            "type":        "header",
            "version":     "1.0",
            "task":        header["task"],
            "name":        header["name"],
            "description": header["description"],
            "path":        header["path"],  # Absolute path to dataset root
            "class_names": header["class_names"],
            "nc":          header.get("nc", len(header["class_names"])),
            "kpt_shape":   header["kpt_shape"],
            "flip_idx":    header["flip_idx"],
            "kpt_names":   header["kpt_names"]["0"]
                           if "0" in header["kpt_names"]
                           else list(header["kpt_names"].values())[0],
        }
        out.write(json.dumps(header_line) + "\n")

        # --- One line per image ---
        for i, (img_path, lbl_path) in enumerate(samples):
            split = split_map[i]
            annotations = parse_label_file(lbl_path)
            
            # Determine the correct virtual dataset path (symlink location, not target)
            dst_dir = VIRTUAL_IMAGES_TRAIN if split == "train" else VIRTUAL_IMAGES_VAL
            virtual_img_path = str(dst_dir / img_path.name)

            image_line = {
                "type":        "image",
                "file":        virtual_img_path,
                "width":       IMAGE_WIDTH,
                "height":      IMAGE_HEIGHT,
                "split":       split,
                "annotations": {
                    "pose": annotations   # list of 17-element rows
                },
            }
            out.write(json.dumps(image_line) + "\n")

    print(f"[INFO] NDJSON written → {NDJSON_OUT}")
    print(f"[INFO] Total image entries: {len(samples)}")


if __name__ == "__main__":
    main()