from config import YOLOPOSE_CLASSES, BIG_DATASET_ROOT
from pathlib import Path


def build_dataset_header():
    data = {}
    dataset_root = Path(BIG_DATASET_ROOT)

    data['type']        = 'dataset'
    data['task']        = 'pose'
    data['name']        = 'v2xradar'
    data['description'] = '4-point bottom-cube pose estimation for roadside traffic monitoring'
    data['path']        = str(dataset_root)
    data['class_names'] = YOLOPOSE_CLASSES
    data['nc']          = len(YOLOPOSE_CLASSES)  # number of classes
    data['kpt_shape']   = [4, 3]  # 4 keypoints, 3 values each (x, y, visibility)
    data['flip_idx']    = [1, 0, 3, 2]

    # kpt_names: keyed by string so it round-trips cleanly through JSON.
    # Index 0 is used for all classes (shared skeleton topology).
    data['kpt_names'] = {
        "0": [
            'front-left-bottom',   # kpt 0
            'front-right-bottom',  # kpt 1
            'rear-right-bottom',   # kpt 2
            'rear-left-bottom',    # kpt 3
        ]
    }

    return data