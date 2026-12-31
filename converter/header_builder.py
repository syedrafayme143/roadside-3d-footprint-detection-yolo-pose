from config import YOLOPOSE_CLASSES, BIG_DATASET_ROOT
from pathlib import Path

def build_dataset_header():
    data = {}
    dataset_root = Path(BIG_DATASET_ROOT)

    data['type'] = 'dataset'
    data['task'] = 'pose'
    data['name'] = 'ZOD'
    data['description'] = 'Converted dataset'
    data['path'] = str(dataset_root)
    data['class_names'] = YOLOPOSE_CLASSES
    data['kpt_shape'] = [4, 3]
    data['flip_idx'] = [1, 0, 3, 2]
    data['kpt_names'] = {0: [
        'front_left',    # 0
        'front_right',   # 1
        'rear_right',  # 2
        'rear_left',   # 3
    ]}

    return data