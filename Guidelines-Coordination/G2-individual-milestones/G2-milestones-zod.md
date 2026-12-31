# Individual Milestones - G2 [zod]
## Author: Danil Afanasyev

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
- [x] 9. Labels path and Provided csv files listing of images per sequence 
- [x] 10. Complied with deadline 6th June 9am
---

## 1. Dataset into Dumbledore

- **Path to raw dataset: `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/zod/`**
- **Path to converted dataset (YOLO Pose format): `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/virtual_dataset`**

---

## 2. Keypoint Visibility

Keypoint visibility was implemented in this code (insert path to your code):

```python
def assign_visibility(self, box3d: Box3D):

    corners = box3d.corners

    BOTTOM_IDX = [3, 2, 1, 0]
    bottom = corners[:4][BOTTOM_IDX]

    z = bottom[:, 2]

    order = np.argsort(z)  # near → far

    labels = np.full(4, 2, dtype=int)

    labels[order[-1]] = 1

    return labels
```

---

## 3. Class Mapping

List class indexes and mention if you merge any classes. 

Classes from my dataset were merged into final classes as shown below:

```python
CLASS_WHITELIST = {
    'Vehicle_Car': 0,
    'Vehicle_Van': 0,
    'Vehicle_Emergency': 0,
    
    'Pedestrian': 1,

    'VulnerableVehicle_Bicycle': 2,
    'VulnerableVehicle_Motorcycle': 2,
    'VulnerableVehicle_PersonalTransporter': 2,

    'Vehicle_Truck': 3,
    'Vehicle_Trailer': 3,
    'Vehicle_HeavyEquip': 3,

    'Vehicle_Bus': 4,
}

YOLOPOSE_CLASSES = {
    0: 'car',
    1: 'pedestrian',
    2: 'bike',
    3: 'trucks',
    4: 'buses',
}
```

---

## 4. Bounding Box Transformations (2D Calculation)

Show where in the label this 2D bounding box information exists, or provide the code used to calculate it:

```python
for annotation in annotations:
    pose_class = CLASS_WHITELIST.get(annotation.subclass)
    if pose_class is None:
        continue

    box2d = annotation.box2d
```

---

## 5. Confusion Matrix and Confusion Matrix Normalised

Generated pictures of Confusion Matrix and Confusion Matrix Normalised after 100 epochs:
*Confusion Matrix – 100 epochs*: ![Confusion matrix](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/confusion_matrix-69600.png)

*Confusion Matrix Normalised – 100 epochs:* ![Confusion matrix normalised](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/confusion_matrix_normalized-69600.png)

---

## 6. Pose Precision Recall Curve

Generated pictures of Pose Precision Recall curve after 100 epochs:
*Pose Presicion Call – 100 epochs:*  ![Pose Presicion Call](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/PosePR_curve-69600.png)

---

## 7. Predictions on Own Dataset

Show predictions of the trained model on your own dataset (preferably videos containing multiple predicted images):
 ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/zod_prediction_1.jpg)
 ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/zod_prediction_2.jpg)

The path to see the predicted images at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/runs/pose/3d-obj-detection/train-4`
---


## 8. Predictions on Other Datasets

Show predictions of the trained model on other datasets (preferably videos containing multiple predicted images):
 *V2X Radar:* ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/v2x_radar_prediction_1.jpg)
 *Dair V2X:* ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/dair_prediction_1.jpg)
 *Lumpi:* ![train1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/assets/dan-assets/lumpi_prediction_1.jpg)

The path to see the predicted images at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/runs/pose/3d-obj-detection/train-4`
---
## 9. Labels path and list of images per sequence
Converted labels path (dumbledore, NDJSON file): `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/zod/zod_carside.ndjson`

Top-ranked list - csv file/directory's path (dumbledore): `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/zod/zod_carside.csv`

Provide a CSV file per sequence containing the images information. This count is calculated based on the converted labels for YOLO Pose, which already includes the number of objects in each camera sensor. Do not base the count on LiDAR frame annotations.

Eight columns are included: Dataset, Sequence, Camera, Frame (LiDAR frame that it belongs to in the original label), Label File Name, Pedestrian Count, Cyclist Count, and Total Pedestrian and Cyclist Count.
Note that if a sequence is not included in your dataset's labels, it can be manually assigned to an observed sequence by examining the images. 

```
Dataset,Sequence,Camera,Frame,Label Name,Pedestrians,Cyclists,Total Number of Pedestrians and Cyclists,Cars,Trucks,Bus
v2xradar,32,2,0000001,v2xradar_0000001,8,5,13,10,2,4
```

---
## 10. Internal Deadline
Note: Internal deadline: 6th June 2026 9am and I expect to have finished everything by [Complete your expected eta, but note if you submit this template after the deadline, your workload will not be included in merged training]
---
