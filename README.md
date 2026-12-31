# Roadside 3D Footprint Detection with YOLO Pose

Traffic cameras see where a vehicle is in the image, but a plain 2D box does not show which way it faces or where it touches the road. This project fine-tunes YOLO pose models to detect road users and predict the four ground corners of each object's 3D box, using public roadside and vehicle datasets converted to one label format.

Models trained on single datasets reached a validation pose mAP@0.5 between **0.261** (ZOD, vehicle view) and **0.955** (LUMPI, roadside view). The code also merges the datasets to train one shared model, but no scores for that model are stored in this repository.

This is a research prototype by Group 006 (SuSe 2026). The output is a footprint in image pixels, not a 3D box in metres.

| Model prediction | Projected dataset labels |
| :---: | :---: |
| ![YOLO pose predictions at a LUMPI intersection, with class scores, 2D boxes and four coloured ground corners per road user](Guidelines-Coordination/assets/richard-assets/d14_1predictionlumpi_on_lumpi_lumpicam6_011293.jpg) | ![Dataset labels for the same LUMPI frame, with green 2D boxes and blue ground footprints](Guidelines-Coordination/assets/richard-assets/lumpicam6_011293_GroundTruthVisualisation.jpg) |

*The same LUMPI frame. Predicted corners closely follow the labels for nearby vehicles, while distant road users overlap and are harder to separate. The notes do not say whether this frame was used for training.*

## Contents

- [Key features](#key-features)
- [How it works](#how-it-works)
- [Evaluation](#evaluation)
- [Quick start](#quick-start)
- [Training on merged data](#training-on-merged-data)
- [LiDAR experiment](#lidar-experiment)
- [Repository guide](#repository-guide)
- [Limitations](#limitations)
- [Credits and license](#credits-and-license)

## Key features

- **One label format.** Five classes and a fixed corner order replace the different annotation schemes of each source dataset.
- **3D labels projected to the image.** Converters use camera calibration to turn 3D boxes into four ground keypoints with visibility flags.
- **Roadside-first merging.** The merge script keeps every valid roadside image and adds a limited share of vehicle images, preferring those that contain pedestrians, bikes, trucks or buses.
- **Image and video inference.** A command-line script draws classes, scores, boxes and footprints on images, video files and streams.

## How it works

```mermaid
flowchart TD
    A[Raw datasets<br/>images, 3D boxes, calibration] --> B[Dataset converters<br/>map classes, project corners]
    B --> C[One NDJSON file per source]
    C --> D[Merge, check images, assign splits]
    D --> E[Copy images and rewrite paths]
    E --> F[Fine-tune YOLO26 pose model]
    C -->|single-dataset baseline| F
    F --> G[Inference on image or video]
    G --> H[Class, score, 2D box<br/>four ground corners]
```

### Label format

Each object is stored as 17 numbers: a class ID, a normalized 2D box, and four keypoints with `x`, `y` and visibility.

| ID | Class | Rule in the [labelling guide](Guidelines-Coordination/README.md) |
| :---: | :--- | :--- |
| 0 | Car | Vehicles shorter than 6 m, including small vans |
| 1 | Pedestrian | People without a bicycle, motorcycle or scooter |
| 2 | Bike | Bicycle, motorcycle or e-scooter with its rider |
| 3 | Truck | Heavy vehicles longer than 6 m, excluding buses |
| 4 | Bus | Public and private buses |

Corners always follow the order front-left, front-right, rear-right, rear-left from the driver's viewpoint, so the footprint also encodes heading. Visibility is `0` for outside the image, `1` for hidden and `2` for visible.

### Design choices

- **Keypoints instead of full 3D regression.** A standard pose model can learn the footprint from a single image. The trade-off is that it does not return depth, height or metric position.
- **NDJSON as the shared format.** Each line describes one image, so sources can be converted separately and combined later.
- **Undistortion for ZOD.** Its fisheye images, boxes and corners are undistorted before training.
- **More weight on the keypoint loss.** The included single-dataset training scripts use `pose=15` and `box=2.5`.

### Technologies

| Purpose | Tools |
| :--- | :--- |
| Detection and keypoints | Ultralytics YOLO26 pose, PyTorch |
| Projection and image processing | NumPy, OpenCV, Pillow |
| Experiment tracking | Comet ML in some training scripts |
| LiDAR experiment | MMDetection3D, PointPillars, Docker |

## Evaluation

The table lists the scores printed on the saved precision-recall plots. Pose mAP@0.5 measures how closely predicted keypoints match the labels in the image. It is not a 3D IoU score.

| Training data | View | Images | Epochs | mAP@0.5 | Car | Pedestrian | Bike | Truck | Bus |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [LUMPI](Guidelines-Coordination/assets/richard-assets/PosePR_curve-lumpiALLsamples-train22png.png) | Roadside | 3,232 ¹ | 100 | **0.955** | 0.939 | 0.923 | 0.937 | 0.981 | 0.995 ² |
| [V2X-Radar](Guidelines-Coordination/assets/richard-assets/PosePR_curvev-2xradar-100epoch-train9.png) | Roadside | 9,471 | 100 | **0.931** | 0.970 | 0.941 | 0.975 | 0.860 | 0.911 |
| [V2X-Seq](Guidelines-Coordination/assets/lavanyaa-assets/v2xseq_infra_pose_PR_curve.png) | Roadside | 11,246 | 100 | **0.915** | 0.916 | 0.910 | 0.947 | 0.966 | 0.837 |
| [V2X-Seq](Guidelines-Coordination/assets/lavanyaa-assets/v2xseq_vehicle_pose_PR_curve.png) | Vehicle | 12,252 | 100 | **0.755** | 0.858 | 0.519 | 0.739 | 0.774 | 0.884 |
| [RoScenes](Guidelines-Coordination/assets/lavanyaa-assets/roscenes_pose_PR_curve.png) | Roadside | 10,000 | 100 | **0.637** | 0.839 | – | – | 0.745 | 0.326 |
| [DAIR-V2X](Guidelines-Coordination/assets/pranav-assets/PosePR_curve-dair-20epoch.png) ³ | Roadside | 4,597 | 20 | **0.454** | 0.818 | 0.071 | – | 0.145 | 0.648 |
| [ZOD](Guidelines-Coordination/assets/dan-assets/PosePR_curve-69600.png) | Vehicle | Not recorded | 100 | **0.261** | 0.443 | 0.212 | 0.229 | 0.291 | 0.128 |

Image counts cover the whole converted dataset, including training images.

1. The [LUMPI notes](Guidelines-Coordination/G2-individual-milestones/G2-milestones-lumpi.md) report 3,232 usable images but also label this run "18k samples", so its exact size is uncertain.
2. The matching [confusion matrix](Guidelines-Coordination/assets/richard-assets/confusion_matrix-lumpiALLsamples-train22.png) contains only 18 labelled buses.
3. This early run used six classes, with bicycle (0.501) and motorcycle (0.543) scored separately.

**What the results show.** Rows use different data, splits and training lengths, so they are not a ranking. The closest comparison is V2X-Seq, where the roadside model scored 0.915 and the vehicle model 0.755. The largest gap was for pedestrians, at 0.910 against 0.519.

**Why the scores may be optimistic.** The V2X-Seq, V2X-Radar and RoScenes converters shuffle individual frames before splitting. Near-identical frames from one camera can therefore land in both training and validation data. Splitting by sequence or location would give a stricter test.

### Transfer to an unseen dataset

![RoScenes model applied to a V2X-Seq intersection, with planters and bollards labelled as cars and the two nearest cars undetected](Guidelines-Coordination/assets/lavanyaa-assets/predict_roscenes_on_v2xseq.jpg)

*A RoScenes model on a V2X-Seq image. It labels planters and bollards as cars and misses the two closest vehicles.*

A [V2X-Seq model on a RoScenes night scene](Guidelines-Coordination/assets/lavanyaa-assets/predict_v2xseq_on_roscenes.jpg) also misses most vehicles. These single examples motivate training on merged data, but they do not measure transfer performance.

## Quick start

Run all commands from the repository root. Datasets and trained weights are not included.

### Inspect the sample labels

This needs only Python 3 and works in Bash and PowerShell. It reads the included V2X-Radar label file.

```shell
python -c "import json, collections as c; r=[json.loads(l) for l in open('converter/v2x-radar_formatting/yolopose_3d.ndjson')][1:]; print(len(r), dict(c.Counter(x['split'] for x in r)), sum(len(x['annotations']['pose']) for x in r))"
```

Expected output, showing images, splits and labelled objects:

```text
9472 {'train': 7577, 'val': 1895} 138447
```

### Run inference

You need trained four-keypoint weights that use the class IDs above. A CUDA GPU is used when available, otherwise the script runs on the CPU.

The [training notes](Guidelines-Coordination/G2-yoloposetrainning.md) describe this environment. They use an Ultralytics development branch that reads local NDJSON files.

```bash
conda create -n ultra python=3.10
conda activate ultra
pip install torch torchvision comet_ml
pip install git+https://github.com/ultralytics/ultralytics@ndjson-local
```

```bash
python Inference/Yolo/inference.py \
  --model path/to/best.pt \
  --source path/to/image.jpg \
  --output results \
  --conf 0.5
```

The script prints each class and confidence, then saves the annotated image as `results/out_image.jpg`. For a video, pass its path to `--source`; the result is saved as `results/<name>_Processed.mp4`. Stream URLs and webcam indexes such as `0` are also accepted.

## Training on merged data

The scripts contain absolute paths from the original workstation. Update the path constants at the top of each file before running it. In `trainMerged.py` and `validateModel.py`, also change the paths passed inside the YOLO calls.

1. Obtain each dataset from its provider and convert it. Check the converter status below first. The ZOD and RoScenes converters also need the `zod` and `roscenes` Python packages.
2. Merge the sources, copy the images, train and evaluate:

```bash
python mergedDataset/mergerWithPriorization.py
python mergedDataset/copyImagesAndCorrectNDJson.py
python mergedDataset/trainMerged.py
python mergedDataset/validateModel.py
```

The merge keeps all valid roadside images and adds vehicle images equal to up to 30% of that number. Roadside images are split 80/10/10 into training, validation and test. Vehicle images are split 80/20 into training and validation, so the test set is roadside only.

`trainMerged.py` fine-tunes `yolo26l-pose.pt` for up to 150 epochs at 640 px with batch size 16. The image copy step checks for 40 GB of free disk space.

### Converter status

| Dataset | Entry point | Status |
| :--- | :--- | :--- |
| ZOD | [converter.py](converter/converter.py) | Writes vehicle-view labels as `yolopose_3d_zod.ndjson`; the merge script expects `zod/zod_carside.ndjson` |
| RoScenes | [converter_roscenes.py](converter/converter_roscenes.py) | Writes file names only; the merge script expects a version with absolute paths |
| V2X-Seq | [converter_v2x_seq.py](converter/converter_v2x_seq.py) | Writes vehicle view; the roadside export is commented out |
| V2X-Radar | [kitti_to_yolopose_cam1.py](converter/v2x-radar_formatting/kitti_to_yolopose_cam1.py), then [build_trainval.py](converter/v2x-radar_formatting/build_trainval.py) | Needs `--keypoints 4`. Uses a different class order, so IDs must be remapped before merging |
| DAIR-V2X | [Builder classes](converter/dair_formatting/dataset.py) | Both views are implemented, but `converter_dair.py` imports settings that no longer exist |
| LUMPI, UrbanIng-V2X | [LUMPI](Guidelines-Coordination/G2-individual-milestones/G2-milestones-lumpi.md) and [UrbanIng-V2X](Guidelines-Coordination/G2-individual-milestones/G2-milestones-urbaning_v2x.md) notes | Conversion is documented, but the code is not included |

## LiDAR experiment

A separate branch of the work prepares point clouds for metric 3D detection with PointPillars. The repository includes a [ZOD LiDAR converter](converter/zod_formatting/lidar_conversion.py), a [dataset builder](mmdetection-builder/create_universal_dataset.py), a [model configuration](mmdetection-builder/pointpillars_hv_secfpn_universal-dataset.py) and a [bird's-eye-view metric](mmdetection-builder/universal_dataset_metric.py).

It cannot be trained from this repository alone because the custom dataset class named in the configuration is missing. No LiDAR scores are stored, and the setup notes describe the Docker environment as not fully tested.

## Repository guide

```text
.
├── converter/                  Dataset converters and label projection
├── analyzer/                   Label checks, statistics and sample drawings
├── mergedDataset/              Merging, training and test evaluation
├── training/                   Single-dataset training and prediction
├── Inference/Yolo/             Image, video and stream inference
├── mmdetection-builder/        PointPillars configuration and Docker files
├── notebooks/zod/              ZOD exploration notebooks
├── Guidelines-Coordination/    Labelling guide, experiment notes and results
├── G3-Guidelines-Coordination-mmdetection/   LiDAR notes and visuals
└── Project-Issues/             Datasets that caused problems
```

Useful starting points are the [labelling guide](Guidelines-Coordination/README.md), the [per-dataset experiment notes](Guidelines-Coordination/G2-individual-milestones) and the [inference script](Inference/Yolo/inference.py).

## Limitations

- **No metric 3D output.** Converting footprints to road coordinates would need camera calibration and a ground-plane model, which the inference script does not use.
- **Inconsistent visibility labels.** Converters choose the hidden corner in different ways, using image height, depth or the source occlusion flag. DAIR-V2X marks the lowest corner in the image as hidden, while the guide marks the highest.
- **Weak rare classes.** Bus AP was 0.326 on RoScenes and 0.128 on ZOD.
- **Folder inference fails.** An invalid text format in `inference.py` raises an error at the first detection. Use single images or video instead.
- **Limited reproducibility.** There is no pinned dependency file or automated test suite. Training scripts for the LUMPI, RoScenes and V2X-Seq results are not included.

## Credits and license

The project builds on [Ultralytics](https://github.com/ultralytics/ultralytics), [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) and the DAIR-V2X, LUMPI, RoScenes, UrbanIng-V2X, V2X-Radar, V2X-Seq and ZOD datasets.

License file is included for the project code. The datasets and upstream tools have their own terms.
