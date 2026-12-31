"""
create_universal_dataset.py

Converts raw custom dataset (points/ + labels/ + ImageSets/) into
MMDetection3D-compatible .pkl info files AND a GT database for ObjectSample.

Supports mixed sample ID naming (e.g. "000001", "Measurement6_000000", etc.)
as long as each ID is unique and listed in ImageSets/train.txt or val.txt.

Usage:
    python tools/create_universal_dataset.py \
        --data-root /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/universal-dataset_gp \
        --out-dir   /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/universal-dataset_gp \
        --splits train val

Output:
    .../universal-dataset_gp/universal-dataset_infos_train.pkl
    .../universal-dataset_gp/universal-dataset_infos_val.pkl
    .../universal-dataset_gp/universal-dataset_dbinfos_train.pkl
    .../universal-dataset_gp/gt_database/
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm


CLASS_NAMES = ['Car', 'Truck', 'Cyclist', 'Pedestrian', 'Bus']
CLASS2IDX   = {c: i for i, c in enumerate(CLASS_NAMES)}

DATA_ROOT = (
    '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector'
    '/datasets-mmdet/universal-dataset_gp'
)


def parse_label_file(label_path: str) -> list:
    instances = []
    if not os.path.exists(label_path):
        return instances
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 8:
                print(f'  [WARN] Malformed line in {label_path}: {line}')
                continue
            x, y, z, dx, dy, dz, yaw = [float(v) for v in parts[:7]]
            class_name = parts[7]
            if class_name not in CLASS2IDX:
                print(f'  [WARN] Unknown class "{class_name}" in {label_path}, skipping.')
                continue
            instances.append(dict(
                bbox_3d=[x, y, z, dx, dy, dz, yaw],
                bbox_label_3d=CLASS2IDX[class_name],
                bbox=[0.0, 0.0, 1.0, 1.0],
                bbox_label=CLASS2IDX[class_name],
                class_name=class_name,
            ))
    return instances


def build_infos(data_root: str, split: str) -> list:
    data_root  = Path(data_root)
    split_file = data_root / 'ImageSets' / f'{split}.txt'
    if not split_file.exists():
        raise FileNotFoundError(f'Split file not found: {split_file}')

    sample_ids = [l.strip() for l in open(split_file) if l.strip()]
    print(f'\n[{split}] Found {len(sample_ids)} samples.')

    # Detect duplicate sample IDs early
    seen_ids = set()
    for sid in sample_ids:
        if sid in seen_ids:
            print(f'  [WARN] Duplicate sample ID in {split}.txt: "{sid}" — check ImageSets/')
        seen_ids.add(sid)

    infos = []
    _seen_sigs: dict = {}   # bbox signature → first sample_id, for dup label detection
    for sample_id in tqdm(sample_ids, desc=f'Processing {split}'):
        pts_path = Path('points') / f'{sample_id}.bin'
        abs_pts  = data_root / pts_path
        if not abs_pts.exists():
            print(f'  [WARN] Missing point cloud: {abs_pts}, skipping.')
            continue
        instances = parse_label_file(
            str(data_root / 'labels' / f'{sample_id}.txt'))
        infos.append(dict(
            sample_idx=sample_id,
            lidar_points=dict(
                lidar_path=str(pts_path),
                num_pts_feats=4,
            ),
            instances=instances,
        ))

        # Warn if this frame's label file is a duplicate of a previous one
        _label_sig = tuple(tuple(inst['bbox_3d']) for inst in instances)
        if _label_sig and _label_sig in _seen_sigs:
            print(f'  [WARN] {sample_id}: labels identical to '
                  f'"{_seen_sigs[_label_sig]}". Check labels/ directory.')
        if _label_sig:
            _seen_sigs[_label_sig] = sample_id

    print(f'  -> {len(infos)} valid samples after filtering.')
    return infos


def points_in_box(points: np.ndarray, box: list) -> np.ndarray:
    cx, cy, cz, l, w, h, yaw = box
    pts   = points[:, :3] - np.array([cx, cy, cz])
    cos_a = np.cos(-yaw)
    sin_a = np.sin(-yaw)
    x_rot =  pts[:, 0] * cos_a - pts[:, 1] * sin_a
    y_rot =  pts[:, 0] * sin_a + pts[:, 1] * cos_a
    z_rot =  pts[:, 2]
    mask  = (
        (np.abs(x_rot) <= l / 2) &
        (np.abs(y_rot) <= w / 2) &
        (np.abs(z_rot) <= h / 2)
    )
    return mask


def build_gt_database(infos: list, data_root: str, out_dir: str) -> dict:
    data_root = Path(data_root)
    db_dir    = Path(out_dir) / 'gt_database'
    db_dir.mkdir(parents=True, exist_ok=True)

    db_infos: dict = {name: [] for name in CLASS_NAMES}

    for info in tqdm(infos, desc='Building GT database'):
        sample_idx = info['sample_idx']
        pts_path   = data_root / info['lidar_points']['lidar_path']
        points     = np.fromfile(str(pts_path), dtype=np.float32).reshape(-1, 4)

        for i, inst in enumerate(info['instances']):
            class_name = inst['class_name']
            box        = inst['bbox_3d']
            label      = inst['bbox_label_3d']

            mask       = points_in_box(points, box)
            obj_points = points[mask]

            if obj_points.shape[0] == 0:
                continue

            db_fname = f'{sample_idx}_{class_name}_{i}.bin'
            db_fpath = db_dir / db_fname
            obj_points.tofile(str(db_fpath))

            db_infos[class_name].append(dict(
                name=class_name,
                path=str(Path('gt_database') / db_fname),
                label=label,
                # Must be ndarray — dbsampler indexes with numpy tuple syntax
                box3d_lidar=np.array(box, dtype=np.float32),
                num_points_in_gt=int(obj_points.shape[0]),
                difficulty=0,
            ))

    for name, entries in db_infos.items():
        print(f'  {name}: {len(entries)} objects')

    return db_infos


def save_pkl(obj, out_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(obj, f)
    print(f'  Saved: {out_path}')


def save_infos_pkl(infos: list, out_path: str):
    """Save frame infos in mmengine BaseDataset wrapped-dict format.

    BaseDataset.load_data_list() requires a dict with 'metainfo' and
    'data_list' keys — a plain list raises TypeError.
    """
    wrapped = dict(
        metainfo=dict(
            classes=CLASS_NAMES,
            dataset='universal-dataset',
            info_version='1.0',
        ),
        data_list=infos,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(wrapped, f)
    print(f'  Saved: {out_path}  ({len(infos)} entries)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default=DATA_ROOT)
    parser.add_argument('--out-dir',   default=DATA_ROOT)
    parser.add_argument('--splits',    nargs='+', default=['train', 'val'])
    args = parser.parse_args()

    train_infos = None
    for split in args.splits:
        infos    = build_infos(args.data_root, split)
        out_path = os.path.join(
            args.out_dir, f'universal-dataset_infos_{split}.pkl')
        save_infos_pkl(infos, out_path)
        if split == 'train':
            train_infos = infos

    if train_infos is not None:
        print('\nBuilding GT database from train split ...')
        db_infos = build_gt_database(train_infos, args.data_root, args.out_dir)
        db_out   = os.path.join(
            args.out_dir, 'universal-dataset_dbinfos_train.pkl')
        save_pkl(db_infos, db_out)
        print(f'\nGT database:  {args.out_dir}/gt_database/')
        print(f'DB infos pkl: {db_out}')

    print('\nDone.')


if __name__ == '__main__':
    main()