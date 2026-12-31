# Individual Milestones - G2 DAIR-V2X

## Key Milestones

Your individual YOLOPose will only be included in the final group/merge training if you have added the following information about your YOLOPose training. Each item needs to be documented with either pictures/videos or code when relevant.
For milestones 2 to 10, you can find detailed guidelines at [Guidelines Coordination by Mo](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/Guidelines-Coordination).

- [x] 1. Downloaded the dataset into Dumbledore
- [x] 2. Implemented the [6. Keypoint Visibility ($v$) Rules](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/Guidelines-Coordination#6-keypoint-visibility-v-rules)
- [x] 3. Followed the [3. Mandatory Class Mapping](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/README.md#3-mandatory-class-mapping)
- [x] 4. Implemented correctly the [5. Bounding Box Transformations (2D Calculation)](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/README.md#5-bounding-box-transformations-2d-calculation)
- [x] 5. Reviewed the Confusion Matrix and Confusion Matrix Normalised
- [x] 6. Reviewed the Pose Precision Recall curve
- [x] 7. Ran predictions on own dataset
- [x] 8. Ran predictions on other datasets
- [ ] 9. Labels path and Provided csv files listing of images per sequence
- [ ] 10. Complied with deadline 6th June 9am

---

## 1. Dataset into Dumbledore

- **Path to raw dataset:**
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/DAIR_V2X_Extracted/cooperative-vehicle-infrastructure/`
Only the infrastructure-side is used. Images are at:
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/DAIR_V2X_Extracted/cooperative-vehicle-infrastructure-infrastructure-side-image-deprecated/cooperative-vehicle-infrastructure-infrastructure-side-image/`

- **Path to converted dataset (YOLO Pose format):**
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/dair_dataset/images/`
NDJSON annotations file: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/dair_dataset/yolopose_3d_dair.ndjson`
Split: 3,677 train / 920 val images (80/20 deterministic split)

---

## 2. Keypoint Visibility

Keypoint visibility was implemented in this code:

Code file: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/dair_formatting/pose.py` Lines 119-132

```python
# Normalize projected 2D keypoints and assign visibility flags
norm_pts = [(pt[0] / width, pt[1] / height) for pt in pts_2d]

# The keypoint with the largest normalised Y value (lowest in image) is
# the most grounded corner — assigned v=1. All other visible corners get v=2.
# Corners projecting outside the image boundaries get v=0.
max_idx = max(range(4), key=lambda i: norm_pts[i][1])

result = [pose_class, cx_n, cy_n, bw_n, bh_n]
for i, (px, py) in enumerate(norm_pts):
    if px < 0 or px > 1 or py < 0 or py > 1:
        v = 0          # out of image frame
    elif i == max_idx:
        v = 1          # most grounded (lowest Y) visible corner
    else:
        v = 2          # visible
    result.extend([clamp(px, 0, 1), clamp(py, 0, 1), v])
```

Keypoint ordering (4 bottom corners of the 3D bounding box):
- K0: rear_left
- K1: rear_right
- K2: front_right
- K3: front_left

---

## 3. Class Mapping

Class mapping found at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/dair_formatting/config_dair.py`

`Tricyclist`, `Barrowlist`, and `TrafficCone` are excluded (no universal class equivalent).
`Car` and `Van` are merged into class 0.

```python
CLASS_WHITELIST = {
    'Car':          0,   # car
    'Van':          0,   # car (merged)
    'Bus':          1,   # bus
    'Truck':        2,   # truck
    'Pedestrian':   3,   # pedestrian
    'Cyclist':      4,   # bicycle
    'Motorcyclist': 6,   # motorcycle
    # Tricyclist, Barrowlist, TrafficCone → excluded
}
```

---

## 4. Bounding Box Transformations (2D Calculation)

The DAIR-V2X labels include a pre-computed `2d_box` field (pixel coordinates) in the per-frame label JSON files at:
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/DAIR_V2X_Extracted/cooperative-vehicle-infrastructure/infrastructure-side/label/camera/{frame_id}.json`

Example label entry:
```json
{
  "2d_box": { "xmin": 464.03, "ymin": 299.31, "xmax": 644.07, "ymax": 365.37 }
}
```

The following code in `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/dair_formatting/pose.py` Lines 88-93 converts these pixel coordinates to normalised YOLO centre-format:

```python
box = label["2d_box"]
cx_n = clamp(((box["xmin"] + box["xmax"]) / 2) / width,  0, 1)
cy_n = clamp(((box["ymin"] + box["ymax"]) / 2) / height, 0, 1)
bw_n = clamp((box["xmax"] - box["xmin"]) / width,         0, 1)
bh_n = clamp((box["ymax"] - box["ymin"]) / height,        0, 1)
```

The 3D keypoints are computed separately by projecting the 4 bottom corners of the 3D box (reconstructed from `3d_location`, `3d_dimensions`, and `rotation`) through the LiDAR→Camera extrinsic and camera intrinsic matrices (Lines 106-116):

```python
# LiDAR frame → camera frame
R = np.array(calib_lidar2cam["rotation"]).reshape(3, 3)
T = np.array(calib_lidar2cam["translation"]).reshape(3, 1)
corners_cam = R @ corners_lidar + T

# Camera frame → image plane
K = np.array(calib_intrinsic["cam_K"]).reshape(3, 3)
uvw = K @ corners_cam
uv = uvw[:2] / uvw[2]   # perspective divide
```

---

## 5. Confusion Matrix and Confusion Matrix Normalised

Trained for 20 epochs on DAIR-V2X (3,677 train / 920 val images). Results saved at:
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/training/runs/pose/train-dair/`

*Confusion Matrix – 20 epochs:*
![Confusion matrix](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/pranav-assets/confusion_matrix-dair-20epoch.png)

*Confusion Matrix Normalised – 20 epochs:*
![Confusion matrix normalised](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/pranav-assets/confusion_matrix_normalized-dair-20epoch.png)

Local paths:
- `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/Guidelines-Coordination/assets/pranav-assets/confusion_matrix-dair-20epoch.png`
- `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/Guidelines-Coordination/assets/pranav-assets/confusion_matrix_normalized-dair-20epoch.png`

---

## 6. Pose Precision Recall Curve

*Pose Precision Recall – 20 epochs:*
![Pose PR curve](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/pranav-assets/PosePR_curve-dair-20epoch.png)

Local path:
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/Guidelines-Coordination/assets/pranav-assets/PosePR_curve-dair-20epoch.png`

---

## 7. Predictions on Own Dataset

Predictions of the trained model on DAIR-V2X infrastructure-side val images.

Model weights: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/training/runs/pose/train-dair/weights/best.pt`

Script used: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/training/predict_dair.py`

![Prediction on DAIR sample 1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/pranav-assets/predict-own-dair-sample1.jpg)

![Prediction on DAIR sample 2](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/pranav-assets/predict-own-dair-sample2.jpg)

All predicted images at:
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/runs/pose/predict-dair/own-dair/`

---

## 8. Predictions on Other Datasets

Predictions of the trained model on ZOD (Zenseact Open Dataset) val images.

![Prediction on ZOD sample 1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/pranav-assets/predict-other-zod-sample1.jpg)

![Prediction on ZOD sample 2](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/pranav-assets/predict-other-zod-sample2.jpg)

All predicted images at:
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/runs/pose/predict-dair/other-zod/`

---

## 9. Labels path and list of images per sequence

Converted labels path (NDJSON file):
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/dair_dataset/yolopose_3d_dair.ndjson`

Top-ranked list - csv file/directory's path (dumbledore):
<!-- Add path after generating the CSV -->

Provide a CSV file per sequence containing the images information. Eight columns are included: Dataset, Sequence, Camera, Frame, Label File Name, Pedestrian Count, Cyclist Count, and Total Pedestrian and Cyclist Count.

```
Dataset,Sequence,Camera,Frame,Label Name,Pedestrians,Cyclists,Total Number of Pedestrians and Cyclists,Cars,Trucks,Bus
dair_v2x,<seq>,infrastructure,<frame_id>,dair_<frame_id>.jpg,<count>,<count>,<total>,<count>,<count>,<count>
```

---

## 10. Internal Deadline

Note: Internal deadline: 6th June 2026 9am and I expect to have finished everything by [complete your expected ETA].

---
