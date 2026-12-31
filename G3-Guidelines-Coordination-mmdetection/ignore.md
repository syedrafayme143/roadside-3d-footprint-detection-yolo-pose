#Ignore these notes

🔴 Below you find some documentation but not relevant as for now just use TEMPLATE at https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/G3-Guidelines-Coordination-mmdetection/G3-individual-milestones
No docker is required for that

Author: Richard J.
---

# MMDetection3D Docker Setup that has  NOT been fully tested but includes the setup that was used by Richard while installing it by source

🔴 Important starting point: Do not try to install mmdetection3d from source, it will corrupt our whole progress. Just use Docker approach. You can follow the hints added below or use your own approach using Docker. 
Refer to developers documentation for more details about what is discussed below.

Three files are needed to build the container:

- **`Dockerfile`** — main image definition, installs all dependencies in order
- **`entrypoint.sh`** — activates the `openmmlab` conda env on every `docker run`
- **`docker-compose.yml`** — convenience wrapper with GPU, shared memory, and volume mounts

---

## Versions that were used for mmdetection v2xradar - Richard

All versions are pinned to mirror an existing working conda environment, not the documentation defaults.

| Package | Version | Why |
|---|---|---|
| Base image | `cuda:12.4.1-cudnn-devel-ubuntu22.04` | NVIDIA has no 24.04 devel image for CUDA 12.4; 22.04 + GCC 13 is the closest match |
| GCC | 13.3.0 | Manually installed to match host (`gcc 13.3.0` on Ubuntu 24.04) — required for custom CUDA op compilation |
| Python | 3.8.20 | Exact version from conda env |
| PyTorch | 2.4.1 (`py3.8_cuda12.4_cudnn9.1.0_0`) | Pinned with exact conda build string including cuDNN 9.1 |
| torchvision | 0.20.0 | Must match PyTorch 2.4.1 |
| CUDA | 12.4 | Confirmed via both `nvcc` and `torch.version.cuda` |
| cuDNN | 9.1.0 (90100) | Embedded in PyTorch build string |
| MMEngine | 0.10.7 | Pinned from env |
| MMCV | 2.1.0 | Pinned from env |
| MMDet | 3.2.0 | Pinned from env |
| MMDet3D | 1.4.0 | Cloned at tag `v1.4.0` (frozen, unlike `dev-1.x`) |
| numpy | <2.0 | numpy 2.0 breaks mmdet3d 1.4.0 compiled extensions |
| spconv | not installed | Not present in source environment |

---

## Build & run
You find good starting Docker files at https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/mmdetection-builder
```bash
# Build
docker build -t mmdet3d:cu124-pt2.4.1 .

# Run
docker run --gpus all --shm-size=16g -it \
  -v /path/to/data:/mmdetection3d/data \
  -v /path/to/checkpoints:/mmdetection3d/checkpoints \
  mmdet3d:cu124-pt2.4.1

# Or with docker-compose
docker compose run mmdet3d
```
## Alternative and simpler approach but most likely not valid for further merging with other datasets
Alternatively you can just test the default Docker installation, to get familiar with Docker but we should follow later on a common Docker settings so it will be possible to merge in the next phase:
```
# build an image with PyTorch 1.9, CUDA 11.1 provided by mmdetection3d developers/docs provided at https://mmdetection3d.readthedocs.io/en/latest/get_started.html
# If you prefer other versions, just modified the Dockerfile
docker build -t mmdetection3d docker/
```
And run it like this:
```
docker run --gpus all --shm-size=8g -it -v {DATA_DIR}:/mmdetection3d/data mmdetection3d
```

# Necessary pre-data converter
🔴 Important starting point: Do not try to install mmdetection3d from source, it will corrupt our whole progress. Just use Docker approach. You can follow the hints added below or use your own approach training PointPillars. 
Refer to developers documentation for more details about what is discussed below.

The custom configuration files that you need to create for your own dataset is at follows:
## First create a converter for both cloud data files and correct label format
```
DIRECTORY STRUCTURE
├── mmdet3d
├── tools
├── configs
├── data
│   ├── custom
│   │   ├── ImageSets
│   │   │   ├── train.txt
│   │   │   ├── val.txt
│   │   ├── points
│   │   │   ├── 000000.bin
│   │   │   ├── 000001.bin
│   │   │   ├── ...
│   │   ├── labels
│   │   │   ├── 000000.txt
│   │   │   ├── 000001.txt
│   │   │   ├── ...
```
## Files
 
### `pointpillars_hv_secfpn_YOURDATASETNAME.py`
Model and training configuration. Defines the PointPillars architecture (PillarFeatureNet → PointPillarsScatter → SECOND backbone → SECONDFPN neck → Anchor3DHead), point cloud range, voxel size, anchor parameters, data pipelines, and training schedule.
 
### `YOURDATASETID_YOURDATASETNAME_dataset.py`
Custom dataset class registered with MMDetection3D. Reads the `.pkl` annotation files produced by `create_v2xradar.py` and parses per-frame instances into `LiDARInstance3DBoxes` for use in the training pipeline.
 
### `create_YOURDATASETNAME.py`
Data preparation script. Converts raw `.bin` point clouds and `.txt` label files into MMDetection3D-compatible `.pkl` info files and a GT database used by the `ObjectSample` augmentation.
 
### `YOURDATASETNAME_metric.py`
Validation metric. Computes per-class AP and mAP using BEV IoU matching between predicted and ground truth boxes. Called automatically at each validation interval during training.
 
### `__init__.py`
Registers the custom dataset class so MMDetection3D's registry can find it via `custom_imports` in the config.
 
---
 
## Data Format
 
| Item | Format |
|------|--------|
| Point clouds | `.bin` — float32 array, shape `(N, 4)` — x, y, z, intensity |
| Labels | `.txt` — one box per line: `x y z dx dy dz yaw class_name` |
| Split lists | `ImageSets/train.txt`, `ImageSets/val.txt` — one sample ID per line |
 
---
Below is the directory that you should have, since you are using Docker a new directory at dumblemdore must be created and just  
```
DIRECTORY STRUCTURE
├── mmdet3d
│   ├──datasets
│   │   ├──__init__.py #this one you add your input
│   ├──evaluation
│   │   ├──metrics
│   │   │  ├──YOURDATASETNAME_metric.py
├── tools
│   ├──create_YOURDATASETNAME.py #this one you create from scratch
├── configs
│   ├──pointpillars
│   │   ├──pointpillars_hv_secfpn_YOURDATASETNAME.py #this one you create 
├── data
│   ├── custom
│   │   ├── ImageSets
│   │   │   ├── train.txt
│   │   │   ├── val.txt
│   │   ├── points
│   │   │   ├── 000000.bin
│   │   │   ├── 000001.bin
│   │   │   ├── ...
│   │   ├── labels
│   │   │   ├── 000000.txt
│   │   │   ├── 000001.txt
│   │   │   ├── ...
```

To train it would be like this, figure out the correct commands:
```
```bash
docker run --gpus all --shm-size=16g --rm \ #this needs to be modified according to the configuration you are running
  -v /path/to/mmdetection3d:/mmdetection3d \
  -v /path/to/data:/mmdetection3d/data \
  -w /mmdetection3d \
  mmdet3d:cu124-pt2.4.1 \
  python tools/train.py configs/pointpillars/pointpillars_hv_secfpn_v2xradar.py
```
