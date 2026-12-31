# Individual Milestones - G2 [v2x-seq]
## Author: Lavanyaa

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
- [x] 9. Labels path and list of images per sequence
- [x] 10. Complied with deadline 6th June 9am

---

## 1. Dataset into Dumbledore

- **Path to raw dataset:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/V2X-Seq`
- **Paths to converted dataset (YOLO Pose format):**
  * **Infrastructure-side:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/datasets/v2x-seq_infraside-753bb496/images` and `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/datasets/v2x-seq_infraside-753bb496/labels`
  * **Vehicle-side (Car-side):** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/datasets/v2x-seq_carside-558a02c5/images` and `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/datasets/v2x-seq_carside-558a02c5/labels`
- **Dataset Size:** Infrastructure-side: 11,246 images, Vehicle-side: 12,252 images

---

## 2. Keypoint Visibility

Keypoint visibility rules were implemented to determine if the 4 bottom-cube corners are out of frame (0), hidden/occluded by the vehicle (1), or visible (2) based on camera depth and heading exceptions.

* **Code file:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/v2x_seq_formatting/pose.py`
```python
# Visibility classification based on camera coordinate depth and standard occlusion
if is_head_on:
    sorted_idxs = np.argsort(depths)
    closest_idxs = sorted_idxs[:2]
    furthest_idxs = sorted_idxs[2:]
    for idx in closest_idxs:
        if inside_mask[idx]:
            visibilities[idx] = 2
    for idx in furthest_idxs:
        if inside_mask[idx]:
            visibilities[idx] = 1
else:
    y_coords = corners_2d[:, 1]
    hidden_idx = np.argmin(y_coords)
    for idx in range(4):
        if inside_mask[idx]:
            if idx == hidden_idx:
                visibilities[idx] = 1
            else:
                visibilities[idx] = 2
```

---

## 3. Class Mapping

Mapped the dataset labels strictly to the project's standard class mapping. The "Barrowlist" category was discarded.

* **Class Mapping Configuration File:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/v2x_seq_formatting/pose.py`
* **Standard Mapping:**
  * **0:** `car` (V2X-Seq `Car`, `Van` < 6.0m)
  * **1:** `pedestrian` (V2X-Seq `Pedestrian`)
  * **2:** `bike` (V2X-Seq `Cyclist`, `Motorcyclist`, `Tricyclist`)
  * **3:** `trucks` (V2X-Seq `Truck` or `Car/Van` >= 6.0m)
  * **4:** `buses` (V2X-Seq `Bus`)

---

## 4. Bounding Box Transformations (2D Calculation)

V2X-Seq bounding boxes are calculated from 3D labels by projecting the 3D corners from the virtual Lidar coordinates to the camera coordinates using the extrinsic matrix, and then projecting them onto the 2D screen coordinate plane using the camera intrinsic matrix. The bounding box values are then normalized between 0.0 and 1.0.

* **Transformation Script:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/v2x_seq_formatting/pose.py`
```python
def project_to_image(points_3d, intrinsic, extrinsic):
    N = points_3d.shape[0]
    points_3d_hom = np.hstack([points_3d, np.ones((N, 1))])
    points_cam = np.dot(extrinsic, points_3d_hom.T).T
    points_2d_hom = np.dot(intrinsic, points_cam[:, :3].T).T
    z = points_2d_hom[:, 2]
    x = points_2d_hom[:, 0] / z
    y = points_2d_hom[:, 1] / z
    mask = z > 0
    return np.vstack([x, y]).T, mask
```

---

## 5. Confusion Matrix and Confusion Matrix Normalised

Generated pictures of Confusion Matrix and Confusion Matrix Normalised after 100 epochs:

### Infrastructure-side (`runs/pose/train-3/`):
*Confusion Matrix – 100 epochs*: ![Infra Confusion Matrix](../assets/lavanyaa-assets/v2xseq_infra_confusion_matrix.png)

*Confusion Matrix Normalised – 100 epochs*: ![Infra Confusion Matrix Normalised](../assets/lavanyaa-assets/v2xseq_infra_confusion_matrix_normalized.png)

### Vehicle-side (`runs/pose/train-3/`):
*Confusion Matrix – 100 epochs*: ![Vehicle Confusion Matrix](../assets/lavanyaa-assets/v2xseq_vehicle_confusion_matrix.png)

*Confusion Matrix Normalised – 100 epochs*: ![Vehicle Confusion Matrix Normalised](../assets/lavanyaa-assets/v2xseq_vehicle_confusion_matrix_normalized.png)

---

## 6. Pose Precision Recall Curve

Generated pictures of Pose Precision Recall curve after 100 epochs:

*Infra Pose PR Curve*: ![Infra Pose PR Curve](../assets/lavanyaa-assets/v2xseq_infra_pose_PR_curve.png)

*Vehicle Pose PR Curve*: ![Vehicle Pose PR Curve](../assets/lavanyaa-assets/v2xseq_vehicle_pose_PR_curve.png)

---

## 7. Predictions on Own Dataset

Show predictions of the trained model on your own dataset:

### Infrastructure-side:
*Predictions*: ![Infra Predictions](../assets/lavanyaa-assets/v2xseq_infra_val_batch0_pred.jpg)
*Ground Truth*: ![Infra Ground Truth](../assets/lavanyaa-assets/v2xseq_infra_val_batch0_labels.jpg)

The path to see predicted images is: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/v2x-seq-experiment/runs/pose/train-3/`

### Vehicle-side:
*Predictions*: ![Vehicle Predictions](../assets/lavanyaa-assets/v2xseq_vehicle_val_batch0_pred.jpg)
*Ground Truth*: ![Vehicle Ground Truth](../assets/lavanyaa-assets/v2xseq_vehicle_val_batch0_labels.jpg)

The path to see predicted images is: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/v2x-seq-vehicle-experiment/runs/pose/train-3/`

---

## 8. Predictions on Other Datasets

Show predictions of the trained model on other datasets:

*Infrastructure-side external predictions path:* `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/v2x-seq-experiment/runs/pose/train-3/predict/` 

*V2X-Seq Infrastructure model predicting on RoScenes sample:*
![V2X-Seq Infrastructure predicting on RoScenes](../assets/lavanyaa-assets/predict_v2xseq_on_roscenes.jpg)

*Vehicle-side external predictions path:* `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/v2x-seq-vehicle-experiment/runs/pose/train-3/predict/`

---

## 9. Labels path and list of images per sequence

- **Converted labels path (dumbledore, NDJSON file):**
  * Infrastructure-side: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/v2x-seq/v2x-seq_infraside.ndjson`
  * Vehicle-side: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/v2x-seq/v2x-seq_carside.ndjson`
- **Top-ranked list - csv file/directory's path (dumbledore):**
  * Infrastructure-side: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/v2x-seq/v2x-seq_infraside.csv`
  * Vehicle-side: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/v2x-seq/v2x-seq_carside.csv`

---

## 10. Internal Deadline
Note: Completed. Checked off and compliant with the June 6th 9:00 AM deadline.