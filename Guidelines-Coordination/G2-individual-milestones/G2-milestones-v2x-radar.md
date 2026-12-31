# Individual Milestones - G2 v2x-radar
Name: Richard J.

## Key Milestones

Your individual YOLOPose will only be included in the final group/merge training if you have added the following information about your YOLOPose training. Each item needs to be documented with either pictures/videos or code when relevant.

- [x] 1. Downloaded the dataset into Dumbledore
- [x] 2. Implemented the [6. Keypoint Visibility ($v$) Rules](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/Guidelines-Coordination#6-keypoint-visibility-v-rules)
- [x] 3. Followed the [3. Mandatory Class Mapping](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/README.md#3-mandatory-class-mapping)
- [x] 4. Implemented correctly the [5. Bounding Box Transformations (2D Calculation)](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/README.md#5-bounding-box-transformations-2d-calculation)
- [x] 5. Reviewed the Confusion Matrix and Confusion Matrix Normalised
- [x] 6. Reviewed the Pose Precision Recall curve
- [x] 7. ⚠️New: Ran predictions on own dataset vs Ground truth label visualisation
- [x] 8. Ran predictions on other datasets
- [x] 9. ⚠️ New: Labels path and reduced dataset 
- [x] 10. ⚠️New: Provide information with number of images of reduced dataset
- [x] 11. Complied with deadline 6th June 9am
---

## 1. Dataset into Dumbledore

- **Path to raw dataset:** 
`/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/V2Xradar-unzipped/V2X-Radar-I/V2X-Radar-I` and note that just Infrastructure side is used*
- **Path to converted dataset (YOLO Pose format):** `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/convertedDatasets/V2X-Radar/images` AND `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/convertedDatasets/V2X-Radar/labels-yolopose4kpt`

---

## 2. Keypoint Visibility

Keypoint visibility was implemented in this code (insert path to your code):

Code file: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/g2-experiment/kitti_to_yolopose_cam1.py`  Lines 226-235 and Lines 250-257
```python
# the following numpy array defines the keypoints Lines 226-235
    corners_obj = np.array([
        [ dx,  dy, -dz],   # 0: front-left-bottom
        [ dx, -dy, -dz],   # 1: front-right-bottom
        [-dx, -dy, -dz],   # 2: rear-right-bottom
        [-dx,  dy, -dz],   # 3: rear-left-bottom
        [ dx,  dy,  dz],   # 4: front-left-top
        [ dx, -dy,  dz],   # 5: front-right-top
        [-dx, -dy,  dz],   # 6: rear-right-top
        [-dx,  dy,  dz],   # 7: rear-left-top
    ])
"""
more code here
"""
# see also the the docstring (lines ~250-257):
def get_8_corners_lidar(cx, cy, cz, l, w, h, yaw):
    """Correction 7: compute 8 corners in lidar frame.
    Corner ordering:
      0: front-left-bottom   1: front-right-bottom
      2: rear-right-bottom   3: rear-left-bottom
      4: front-left-top      5: front-right-top
      6: rear-right-top      7: rear-left-top
    """
```

---

## 3. Class Mapping

List class indexes and mention if you merge any classes. 
No merge of classes but "Misc" class was not included at all. The class mapping found at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/g2-experiment/config.py`

```python
# lines 11-17
YOLOPOSE_CLASSES = {
    0: "car",
    1: "pedestrian",
    2: "bike",
    3: "trucks",
    4: "buses",
}
```

---

## 4. Bounding Box Transformations (2D Calculation)

Show where in the label this 2D bounding box information exists, or provide the code used to calculate it: The dataset included the 2D boxes in column 5 bbox left to 7 bbox bottom as it follows kitti-based format (see for example label `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/V2Xradar-unzipped/V2X-Radar-I/V2X-Radar-I/training/label_2/000000.txt`) 

The following script was used `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/g2-experiment/kitti_to_yolopose_cam1.py` to retrieve the 2D boxes and labels in image space, for camera 1

---

## 5. Confusion Matrix and Confusion Matrix Normalised

Generated pictures of Confusion Matrix and Confusion Matrix Normalised after 100 epochs:
*Confusion Matrix – 100 epochs*: ![Confusion matrix](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/richard-assets/confusion_matrix-v2xradar-100epoch-train9.png)

*Confusion Matrix Normalised – 100 epochs:* ![Confusion matrix normalised](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/richard-assets/confusion_matrix_normalized-v2xradar-100epoch-train9.png)


---

## 6. Pose Precision Recall Curve

Generated pictures of Pose Precision Recall curve after 100 epochs:
*Pose Presicion Call – 100 epochs:*  ![Pose Presicion Call](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/richard-assets/PosePR_curvev-2xradar-100epoch-train9.png)

---

## 7. A. Predictions on Own Dataset vs B. Ground Truth labels visualisation vs C. Projected labels into image space
A. Predictions on Own Dataset:

Show predictions of the trained model on your own dataset (preferably videos containing multiple predicted images):
 ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/richard-assets/v2xradar_001144.jpg)

The path to see the predicted images at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/g2-experiment/runs/pose/runs/pose/predict-4`

B. Ground Truth labels visualisation example:
 ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/richard-assets/001118_vis.jpg)


C. Projected labels into image space example:

 ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/richard-assets/000000_viz.jpg)

## 8. Predictions on Other Datasets

Show predictions of the trained model on other datasets (preferably videos containing multiple predicted images):
 ![predict](/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/g2-experiment/runs/pose/runs/pose/predict-6-v2x-seq)
 
The path to see the predicted images at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Experiments/g2-experiment/runs/pose/runs/pose/predict-6-v2x-seq`

---
---
## 9. Labels path and reduced dataset 
Converted labels path (dumbledore, NDJSON file): `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/v2xradar/v2xradar_infraside.ndjson`
⚠️New: In this step you reduce your dataset, in case it is necessary. Note that not all dataset should be reduced, only when necessary as discussed

---
## ⚠️New: 10. Provide information with number of images of reduced dataset
Usable total number of Images? -> 9471
Total Number of USEFULL Images on Infrustructure side? 9471
Total Number of USEFULL Images on Car side? 0

---
## 11. Internal Deadline
Note: Internal deadline: 6th June 2026 9am and I expect to have finished everything by [Complete your expected eta, but note if you submit this template after the deadline, your workload will not be included in merged training]
---
