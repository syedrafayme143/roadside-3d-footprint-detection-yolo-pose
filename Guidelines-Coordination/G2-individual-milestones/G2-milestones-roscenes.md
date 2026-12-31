# Individual Milestones - G2 [roscenes]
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

- **Path to raw dataset:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/RoScenes/roscenes_final_validation`
- **Path to converted dataset (YOLO Pose format):** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/datasets/roscenes-81d4c70b/images` and `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/datasets/roscenes-81d4c70b/labels`
- **Dataset Size:** 10,000 images (Infrastructure/Roadside side: 10,000, Car/Vehicle side: 0)

---

## 2. Keypoint Visibility

Keypoint visibility rules were implemented to determine if the 4 bottom-cube corners are out of frame (0), hidden/occluded by the vehicle (1), or visible (2) based on camera depth and heading exceptions.

* **Code file:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/roscenes_formatting/pose.py`
```python
# Visibility classification based on camera coordinate depth and Y-axis standard occlusion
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

Mapped the dataset labels strictly to the project's standard class mapping. The "Misc" or unmapped categories were discarded.

* **Class Mapping Configuration File:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/roscenes_formatting/config_roscenes.py` (or shared `Git-Repo/converter/config.py`).
* **Standard Mapping:**
  * **0:** `car` (RoScenes `car`, `van` < 6.0m)
  * **1:** `pedestrian` (RoScenes `pedestrian`)
  * **2:** `bike` (RoScenes `cyclist`, `motorcyclist`, `tricyclist`)
  * **3:** `trucks` (RoScenes `truck` or `car/van` >= 6.0m)
  * **4:** `buses` (RoScenes `bus`)

---

## 4. Bounding Box Transformations (2D Calculation)

RoScenes bounding boxes are projected from 3D camera-frame annotations onto the 2D image plane using camera intrinsics. The bounding box values are then normalized between 0.0 and 1.0.

* **Transformation Script:** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Git-Repo/converter/roscenes_formatting/pose.py`
```python
# 3D bounding box corners in object coordinates projected via camera intrinsics
# u = (X * K_0,0 / Z) + K_0,2
# v = (Y * K_1,1 / Z) + K_1,2
corners_2d_proj = []
for pt in box_3d:
    X, Y, Z = pt
    if Z > 0.1:
        u = (X * intrinsics[0][0] / Z) + intrinsics[0][2]
        v = (Y * intrinsics[1][1] / Z) + intrinsics[1][2]
    else:
        u, v = 0.0, 0.0
    corners_2d_proj.append([u, v])
```

---

## 5. Confusion Matrix and Confusion Matrix Normalised

Generated pictures of Confusion Matrix and Confusion Matrix Normalised after 100 epochs:

*Confusion Matrix – 100 epochs*: ![Confusion Matrix](../assets/lavanyaa-assets/roscenes_confusion_matrix.png)

*Confusion Matrix Normalised – 100 epochs*: ![Confusion Matrix Normalised](../assets/lavanyaa-assets/roscenes_confusion_matrix_normalized.png)

---

## 6. Pose Precision Recall Curve

Generated pictures of Pose Precision Recall curve after 100 epochs:

*Pose Precision Recall – 100 epochs*: ![Pose PR Curve](../assets/lavanyaa-assets/roscenes_pose_PR_curve.png)

---

## 7. Predictions on Own Dataset

Show predictions of the trained model on your own dataset:

*Predictions on Own Dataset*: ![Validation Predictions](../assets/lavanyaa-assets/roscenes_val_batch0_pred.jpg)
*Ground Truth labels*: ![Validation Ground Truth](../assets/lavanyaa-assets/roscenes_val_batch0_labels.jpg)

The path to see the predicted images is at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/roscenes-experiment/runs/pose/train-5/`

---

## 8. Predictions on Other Datasets

*Predictions on external datasets:* `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/roscenes-experiment/runs/pose/train-5/predict/` (testing model generalization on V2X-Seq).

*RoScenes model predicting on V2X-Seq sample:*
![RoScenes predicting on V2X-Seq](../assets/lavanyaa-assets/predict_roscenes_on_v2xseq.jpg)

---

## 9. Labels path and list of images per sequence

- **Converted labels path (dumbledore, NDJSON file):** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/roscenes/roscenes.ndjson`
- **Top-ranked list - csv file/directory's path (dumbledore):** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/roscenes/roscenes.csv`

---

## 10. Internal Deadline
Note: Completed. Checked off and compliant with the June 6th 9:00 AM deadline.