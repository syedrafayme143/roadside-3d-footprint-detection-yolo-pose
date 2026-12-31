# Individual Milestones - G2 UrbanIng-V2X
## Author: Swarali Purao

## Key Milestones

Your individual YOLOPose will only be included in the final group/merge training if you have added the following information about your YOLOPose training. Each item needs to be documented with either pictures/videos or code when relevant.
For milestones 2 to 10, you can find detailed guidelines at [Guidelines Coordination by Mo](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/Guidelines-Coordination).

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

- Path to raw dataset:  /media/dumbledore/Data/UrbanIng-V2X/dataset/ and note that just Infrastructure side is used
- Path to converted dataset (YOLO Pose format / Master Matrix Index):
Carside: /media/dumbledore/Data/UrbanIng-V2X/virtual_datasets
Infraside: /media/dumbledore/Data/UrbanIng-V2X/virtual_datasets_infra

---

## 2. Keypoint Visibility

Keypoint visibility was implemented in this code Path:
/media/dumbledore/Data/UrbanIng-V2X/converter_infra/urbaning_formatting/dataset.py 
/media/dumbledore/Data/UrbanIng-V2X/converter/urbaning_formatting/dataset.py 

```python
# Re-order keypoints to FL, FR, RR, RL
bottom_corners = bottom_corners[::-1]

# Find index with the lowest Y coordinate (closest to top, y=0)
min_y_idx = np.argmin(bottom_corners[:, 1])
visibilities = []
for k_idx, pt in enumerate(bottom_corners):
    kx, ky, visibility = pt
    # 0 = not visible / out of frame
    if visibility == 0 or kx < 0 or kx >= img_w or ky < 0 or ky >= img_h:
        v = 0
    # 1 = labeled but occluded (furthest corner is occluded by vehicle body)
    elif k_idx == min_y_idx:
        v = 1
    # 2 = visible and labeled
    else:
        v = 2
    visibilities.append(v)

```

---

## 3. Class Mapping

The infrastructure dataset enforces the core whitelist matching criteria required by the unified project configuration. Undefined or generic target blocks (such as "Misc") were entirely omitted to ensure optimal precision metrics during training data passes. 
/media/dumbledore/Data/UrbanIng-V2X/converter_infra/urbaning_formatting/config_urbaning.py
```python
CLASS_WHITELIST = {
    'Car': 0,
    'Van': 0,
    'OtherVehicle': 0,
    'Pedestrian': 1,
    'OtherPedestrians': 1,
    'Cyclist': 2,
    'Motorcycle': 2,
    'EScooter': 2,
    'Truck': 3,
    'Trailer': 3,
    'Bus': 4
}

```

---

## 4. Bounding Box Transformations (2D Calculation)

The 2D bounding boxes are calculated dynamically by executing a maximum bounding envelope transformation sequence over the camera's visual field. The script projects real-world 3D dimensions onto the image coordinates plane using the camera's internal focal matrix parameters.

Code file: /media/dumbledore/Data/UrbanIng-V2X/converter_infra/urbaning_formatting/projection.py

```python
# Compute maximum visual bounding box dimensions using ALL 8 corner limits
xmin = np.min(valid_pts[:, 0])
xmax = np.max(valid_pts[:, 0])
ymin = np.min(valid_pts[:, 1])
ymax = np.max(valid_pts[:, 1])

bbox_2d = [max(0, xmin), max(0, ymin), min(img_w, xmax), min(img_h, ymax)]

```

## 5. Confusion Matrix and Confusion Matrix Normalised
Carside
<img width="3000" height="2250" alt="image" src="https://github.com/user-attachments/assets/560dc72f-2b22-4d34-9d18-2fe9a2757747" />
<img width="3000" height="2250" alt="image" src="https://github.com/user-attachments/assets/a7bf0075-b26b-412f-bb10-029320ec853a" />

Infra
<img width="3000" height="2250" alt="image" src="https://github.com/user-attachments/assets/3a021d8b-58e5-4e55-88f3-03b7480c3c10" />
<img width="3000" height="2250" alt="image" src="https://github.com/user-attachments/assets/06ad1316-ec09-488e-82bd-f3f1cc12a560" />


---

## 6. Pose Precision Recall Curve
Carside
<img width="2250" height="1500" alt="image" src="https://github.com/user-attachments/assets/6af10282-74b1-478c-b3f2-6ab697ddea3b" />

Infra
<img width="2250" height="1500" alt="image" src="https://github.com/user-attachments/assets/5188d536-d857-47d5-9559-03642660111a" />



---

## 7. A. Predictions on Own Dataset vs B. Ground Truth labels visualisation vs C. Projected labels into image space
Carside
<img width="1920" height="1100" alt="image" src="https://github.com/user-attachments/assets/10f8ed3f-e6a4-4857-ac1b-547aed2765c4" />
<img width="1920" height="1100" alt="image" src="https://github.com/user-attachments/assets/f08f1e75-bf3f-4cca-9c1b-a6abb6846ab2" />
<img width="1920" height="1100" alt="image" src="https://github.com/user-attachments/assets/242fe07b-2a43-4362-951b-cb2c5e91be68" />

Infraside
<img width="1920" height="1464" alt="image" src="https://github.com/user-attachments/assets/9c97f766-f14f-42e4-a7f5-42fb3d8862cf" />
<img width="1920" height="1464" alt="image" src="https://github.com/user-attachments/assets/1f43e6b5-2e58-4d96-b66b-acdaa274b83b" />





---


## 8. Predictions on Other Datasets

Show predictions of the trained model on other datasets (preferably videos containing multiple predicted images):

---
## 9. Labels path and reduced dataset 
Converted labels path (Master NDJSON Index on Dumbledore): 
carside:/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/urbaning_v2x/urbaning_v2x_carside.ndjson
Infraside:/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/urbaning_v2x/urbaning_v2x_infraside.ndjson


---
## ⚠️New: 10. Provide information with number of images of reduced dataset
Usable total number of Images: 34,415

Total Number of USEFUL Images on Infrastructure side: 20,765

Total Number of USEFUL Images on Car side: 13,650

---
## 11. Internal Deadline
Note: Internal deadline: 6th June 2026 9am and I expect to have finished everything by [Complete your expected eta, but note if you submit this template after the deadline, your workload will not be included in merged training]
---
