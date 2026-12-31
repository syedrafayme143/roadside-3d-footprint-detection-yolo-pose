# Individual Milestones - G2 [Insert your dataset name]
## Author: Richard Jimenez

## Key Milestones

Your individual YOLOPose will only be included in the final group/merge training if you have added the following information about your YOLOPose training. Each item needs to be documented with either pictures/videos or code when relevant.
For milestones 2 to 10, you can find detailed guidelines at [Guidelines Coordination by Mo](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/Guidelines-Coordination).

- [x] 1. Downloaded the dataset into Dumbledore
- [ ] 2. Implemented the [6. Keypoint Visibility ($v$) Rules](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/Guidelines-Coordination#6-keypoint-visibility-v-rules)
- [ ] 3. Followed the [3. Mandatory Class Mapping](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/README.md#3-mandatory-class-mapping)
- [ ] 4. Implemented correctly the [5. Bounding Box Transformations (2D Calculation)](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/Guidelines-Coordination/README.md#5-bounding-box-transformations-2d-calculation)
- [ ] 5. Reviewed the Confusion Matrix and Confusion Matrix Normalised
- [ ] 6. Reviewed the Pose Precision Recall curve
- [ ] 7. ⚠️New: Ran predictions on own dataset vs Ground truth label visualisation
- [ ] 8. Ran predictions on other datasets
- [ ] 9. ⚠️ New: Labels path and reduced dataset 
- [ ] 10. ⚠️New: Provide information with number of images of reduced dataset
- [ ] 11. Complied with deadline 6th June 9am
---

## 1. Dataset into Dumbledore

- **Path to raw dataset:**
- **Path to converted dataset (YOLO Pose format):**

---

## 2. Keypoint Visibility

Keypoint visibility was implemented in this code (insert path to your code):

```python
# Insert code
```

---

## 3. Class Mapping

List class indexes and mention if you merge any classes. 

```python
# Insert code
```

---

## 4. Bounding Box Transformations (2D Calculation)

Show where in the label this 2D bounding box information exists, or provide the code used to calculate it:

---

## 5. Confusion Matrix and Confusion Matrix Normalised

Generated pictures of Confusion Matrix and Confusion Matrix Normalised after 100 epochs:
Note: If this metrics shows NAs/0 values, your individual dataset will be not included. 

---

## 6. Pose Precision Recall Curve

Generated pictures of Pose Precision Recall curve after 100 epochs:
Note: If this metrics shows NAs/0 values, your individual dataset will be not included.

---

## 7. A. Predictions on Own Dataset vs B. Ground Truth labels visualisation vs C. Projected labels into image space
⚠️New: Show predictions of the trained model on your own dataset (preferably videos containing multiple predicted images); Show Ground Truth labels visualisation to compare with and also projected labels into image space:
🔴This is one of the most relevant milestones. Please document it accordingly, if it did not work also document it in here.

---


## 8. Predictions on Other Datasets

Show predictions of the trained model on other datasets (preferably videos containing multiple predicted images):

---
## 9. Labels path and reduced dataset 
Converted labels path (dumbledore, NDJSON file):
⚠️New: In this step you reduce your dataset, in case it is necessary. Note that not all dataset should be reduced, only when necessary as discussed

---
## ⚠️New: 10. Provide information with number of images of reduced dataset
Usable total number of Images?
Total Number of USEFULL Images on Infrustructure side?
Total Number of USEFULL Images on Car side?

---
## 11. Internal Deadline
Note: Internal deadline: 6th June 2026 9am and I expect to have finished everything by [Complete your expected eta, but note if you submit this template after the deadline, your workload will not be included in merged training]
---
