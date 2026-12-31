
# Dataset Standardization and YOLO-Pose Conversion Guide
**Project:** Universal Roadside 3D Object Detector (Group 006 - SuSe 2026)  
**Target Format:** Ultralytics YOLO-Pose via Single NDJSON File per Source

**Author: Mo**
---

## 1. Project Overview & Your Goal
To train our universal 3D roadside object detector, everyone in the team must deliver their designated dataset annotation in the exact same format. 

**It does not matter what raw format your dataset originally uses.** Your task is to write a conversion script that processes your raw data, standardizes the annotations, maps the classes, and outputs a single ```.ndjson``` file for your assigned source.

> 💡 **NDJSON Advantage:** Since we are using the NDJSON format, **you do NOT need to manually move, copy, or rename the raw image files into train/val folders.** The images will remain in their original source directories on the workstation, and our script will reference them directly via **absolute** paths.

---

## 2. Universal Workspace Architecture & Multi-NDJSON Logic
All final converted ```.ndjson``` files must be exported directly into our local workstation path. You must create a main folder named exactly after your dataset (**all lowercase, no spaces**).

### Workspace Path
```text
/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/{datasetname}/
```

### Output Structure
Depending on your assigned dataset, you must follow one of these file naming structures:

* **Case A: Your dataset contains BOTH perspectives(car-side (ego) and infrastructure-side (roadside)):** You must generate two separate NDJSON files exactly like this:
```text
/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/{datasetname}/
├── {datasetname}_carside.ndjson
└── {datasetname}_infraside.ndjson
```

* **Case B: Your dataset ONLY contains Car-side (Ego) images:** You must generate a single NDJSON file named after that perspective:
```text
/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/{datasetname}/
└── {datasetname}_carside.ndjson
```

* **Case C: Your dataset ONLY contains Infra-side (Roadside) images:** You must generate a single NDJSON file named after that perspective:
```text
/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/{datasetname}/
└── {datasetname}_infraside.ndjson
```

---

## 3. Mandatory Class Mapping
Every single object present in your raw dataset must be forced into one of our 5 universal classes. Map them carefully according to these definitions:

| Class ID | Class Name | Inclusion Rules & Edge Cases |
| :--- | :--- | :--- |
| **0** | `car` | Standard sedans, SUVs, small vans, and **any vehicle shorter than 6 meters**. This explicitly includes small trailers (**Anhänger**) hitched to passenger cars—do not discard them! |
| **1** | `pedestrian`| Standing or walking humans. This **only** includes people without a bicycle, motorcycle, or scooter. |
| **2** | `bike` | Any bicycle, motorcycle, or e-scooter **with a rider** treated as a single unified object. If your dataset splits rider and bike into separate annotations, your script must merge them into one outer bounding box. |
| **3** | `trucks` | All heavy utility vehicles **longer than 6 meters** (excluding buses). This includes cargo trucks, mini-trucks, tractor-trailers, and empty truck cabins. |
| **4** | `buses` | All public/private transit buses. If your dataset splits articulated buses (two-part city buses) into two labels, your script must merge them into a single outer bounding box. |

### Class Reference Gallery 
Click on each class to expand and view multiple visual examples and edge cases:

<details>
<summary><b>📷 Class 0: car (Click to expand)</b></summary>

* **Example 1: Standard Sedan / SUV**
  ![Car Example](assets/car5.webp)
* **Example 2: Vehicle with Trailer (Anhänger)**
  ![Car Example](assets/car1.jpg)
* **Example 3: Small Van (< 6 meters)**
  ![Car Example](assets/car2.jpg)

</details>

<details>
<summary><b>📷 Class 1: pedestrian (Click to expand)</b></summary>

* **Example 1:**
 ![Car Example](assets/ped1.jpg)
* **Example 2:**
  ![Car Example](assets/ped2.png)

</details>

<details>
<summary><b>📷 Class 2: bike (Click to expand)</b></summary>

* **Example 1: Bicycle with Rider**
  ![Car Example](assets/bike1.webp)
* **Example 2: Bicycle with Rider**
  ![Car Example](assets/bike4.jpg)

</details>

<details>
<summary><b>📷 Class 3: trucks (Click to expand)</b></summary>

* **Example 1: Heavy Cargo Truck (> 6 meters)**
   ![Car Example](assets/truck1.jpg)
* **Example 2: Heavy Cargo Trucks**
   ![Car Example](assets/truck2.webp)

</details>

<details>
<summary><b>📷 Class 4: buses (Click to expand)</b></summary>

* **Example 1: Standard City Bus**
  ![Car Example](assets/bus3.jpg)
  ![Car Example](assets/bus4.jpg)

* **Example 2: Articulated Bus (Two-part / Merged)**
  ![Car Example](assets/bus2.jpg)
  ![Car Example](assets/bus1.jpg)

</details>


---

## 4. Keypoint Definition & Sequence (3D Bottom-Cube)
Our project performs an adapted 3D detection by predicting the **4 bottom-corners of the 3D bounding cube** resting on the ground plane. 

The ordering of these 4 keypoints must be identical across all datasets. Imagine you are sitting in the driver’s seat (or from the perspective of the pedestrian/rider) looking forward:
* **K0:** Front-Left corner
* **K1:** Front-Right corner
* **K2:** Rear-Right corner
* **K3:** Rear-Left corner

![Car Example](assets/keypoints.png)

> ⚠️ **CRITICAL:** Camera viewpoint angles do not change this sequence. K1 is always the object's front-left, regardless of whether the camera sees it from behind or from the side.

---

## 5. Bounding Box Transformations (2D Calculation)
YOLO-Pose requires a standard 2D bounding box surrounding the object alongside its keypoints. 

> 📝 **Visual Representation Note:** When a 3D bounding box is projected onto a 2D image plane, the extreme edges of the 3D wireframe usually extend further out than a tightly enclosed 2D vehicle box. The 3D projected box is typically **bigger / outside** the enclosed 2D bounding box boundaries.

### Case A: Your Dataset Already Has 2D Bounding Boxes
Simply use the provided 2D coordinates, but ensure you convert them to the normalized YOLO format.

### Case B: Your Dataset ONLY Has 3D Bounding Boxes
Project the 3D bounding box vertices onto the 2D image plane to find all 8 corner coordinates $(x_1, y_1)$ through $(x_8, y_8)$. Use the following mathematical flow to extract the outer 2D envelope bounding box:

1. **Find extreme pixel boundaries:**
   $$x_{min} = \min(x_1, x_2, \dots, x_8)$$
   $$x_{max} = \max(x_1, x_2, \dots, x_8)$$
   $$y_{min} = \min(y_1, y_2, \dots, y_8)$$
   $$y_{max} = \max(y_1, y_2, \dots, y_8)$$

2. **Calculate absolute box metrics:**
   $$\text{width} = x_{max} - x_{min}$$
   $$\text{height} = y_{max} - y_{min}$$

3. **Calculate pixel center coordinates:**
   $$x_{center} = x_{min} + \frac{\text{width}}{2}$$
   $$y_{center} = y_{min} + \frac{\text{height}}{2}$$

4. **Normalize:** Divide these dimensions by the full image width and height to get final relative values between $0.0$ and $1.0$.


![Car Example](assets/boundingbox.png)

#### As you can see, the RED rectangle is the 2D Bounding box of Object which has generated using above approach.
---

## 6. Keypoint Visibility ($v$) Rules
Each of our 4 keypoints contains 3 parameters: ```[x, y, v]```. The visibility channel ($v$) must strictly follow these updated definitions based on official requirements:

* **$v = 0$ (Not Labeled / Out of Frame):** Use this if the keypoint is located **completely outside** the image boundaries (e.g., cut off by the edge of the frame). Any point outside gets a `0`.
* **$v = 1$ (Labeled but Not Visible / Occluded):** Use this if the keypoint is inside the image frame, but hidden or occluded behind an object, vehicle body part, or obstacle.
* **$v = 2$ (Labeled and Visible):** Use this if the keypoint is clearly seen in the image.

### Operational Rules for Automatic Occlusion Mapping:
* **The Y-Axis Rule:** For standard camera angles, the bottom-cube point with the **absolute lowest $y$-coordinate value** (closest to the **top** edge of the image frame where $y = 0$) represents the back hidden corner. If this point is inside the image frame, assign it $v = 1$. If it falls outside the image boundary, assign it $v = 0$.

![Car Example](assets/keypoints.png)

For example, in this case K0,K1,K3 are visible so we set them as 2, and for K2 we set 1. In this case as you see K2 has the lowest Y value.

* **Head-on / Rear Camera View Exception:** If the camera is facing the vehicle completely straight-on, the two rear points fall directly behind the front points. In this specific scenario, the two inner/hidden points are assigned $v = 1$ (if inside the frame), and the two visible outer points are assigned $v = 2$.

![Car Example](assets/head-on.png)

---

## 7. Dataset-Specific Filtering & Split Requirements
You must filter your designated dataset and assign the training, validation, and test flags using the exact parameters agreed upon below. 

> ⚠️ **MANDATORY RANDOMIZATION:** When assigning images to your `train`, `val`, or `test` splits based on the percentages below, your script **MUST fully randomize (shuffle)** the images first. Do not just take the first X% blocks of frames sequentially, as this introduces temporal bias into the splits.

| Dataset Name | Perspective Type | % of Images Required | Split: Train 80% | Split: Val 10% | Split: Test 10% | Comments & Specific Focus |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Dair-v2x** | Infra side | ?% | ?% | ?% | ?% | --- |
| **Dair-v2x** | Car side | ?% | ?% | ?% | ?% | --- |
| **A9-intersection** | Infra side | ?% | ?% | ?% | ?% | --- |
| **V2x-seq** |  Infra side | ?% | ?% | ?% | ?% | --- |
| **V2x-seq** | Car side | ?% | ?% | ?% | ?% | --- |
| **V2x radar** | Infra side | 33% | ?% | ?% | ?% | --- |
| **V2x radar** | Car side | 0% | 0% | 0% | 0% | --- |
| **LUMPI** | Infra side | 40% | ?% | ?% | ?% | --- |
| **Urbaning v2x** | Infra side | 100% | ?% | ?% | ?% | --- |
| **Urbaning v2x** | Car side | ?% | ?% | ?% | ?% | --- |
| **RoScenes** | Infrastructure side | ?% | ?% | ?% | ?% | --- |

---

## 8. Final Output: The `.ndjson` Structure
Instead of text file grids, we store everything in a single Newline Delimited JSON file per source where each line is a distinct valid JSON object string.

### Line 1: Static Dataset Header
The very first line must look exactly like this object. Note that **absolute paths** to the global dataset workspace on our workstation are required here:

```json
{"type": "dataset", "task": "pose", "name": "Universal_Roadside_3D_Detector", "description": "4-point bottom-cube pose estimation for roadside traffic monitoring", "url": "https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector", "class_names": {"0": "car", "1": "pedestrian", "2": "bike", "3": "Trucks", "4": "Buses"}, "kpt_shape": [4, 3] "bytes": 0, "version": 0, "created_at": "2026-05-05T00:00:00Z", "updated_at": "2026-05-05T00:00:00Z"}
```

### Lines 2 to End: Image Entries
Every subsequent line handles exactly one image. If an image contains multiple objects, append each object's data as a new array inside the single ```"pose"``` list. **The file paths must be absolute paths.**

* **Structure Example (Single Object):**
```json
{"type": "image", "file": "/media/dumbledore/Data/Raw_Datasets/Kitti/images/000001.jpg", "width": 1242, "height": 375, "split": "train", "annotations": {"pose": [[0, 0.512, 0.355, 0.210, 0.180, 0.580, 0.420, 2, 0.440, 0.420, 2, 0.590, 0.310, 1, 0.430, 0.310, 1]]}}
{"type": "image", "file": "/media/dumbledore/Data/Raw_Datasets/Kitti/images/000002.jpg", "width": 1242, "height": 375, "split": "Val", "annotations": {"pose": [[0, 0.512, 0.355, 0.210, 0.180, 0.580, 0.420, 2, 0.440, 0.420, 2, 0.590, 0.310, 1, 0.430, 0.310, 1]]}}

```

* **Structure Example (Multiple Objects in same image):**
```json
{"type": "image", "file": "/media/dumbledore/Data/Raw_Datasets/Kitti/images/000003.jpg", "width": 1242, "height": 375, "split": "val", "annotations": {"pose": [[0, 0.512, 0.355, 0.210, 0.180, 0.580, 0.420, 2, 0.440, 0.420, 2, 0.590, 0.310, 1, 0.430, 0.310, 1], [1, 0.215, 0.640, 0.050, 0.120, 0.220, 0.680, 2, 0.230, 0.680, 2, 0.225, 0.610, 0.0, 0.212, 0.610, 1]]}}
{"type": "image", "file": "/media/dumbledore/Data/Raw_Datasets/Kitti/images/000004.jpg", "width": 1242, "height": 375, "split": "train", "annotations": {"pose": [[0, 0.512, 0.355, 0.210, 0.180, 0.580, 0.420, 2, 0.440, 0.420, 2, 0.590, 0.310, 1, 0.430, 0.310, 1], [1, 0.215, 0.640, 0.050, 0.120, 0.220, 0.680, 2, 0.230, 0.680, 2, 0.225, 0.610, 0.0, 0.212, 0.610, 1]]}}
```

> ⚠️ **CRITICAL FOR SPLITS:** Ensure your shuffling logic correctly sets the value of the ```"split"``` key to either ```"train"```, ```"val"```, or ```"test"``` inside each image's JSON record based on the percentages outlined in Section 7.

---

## 9. Common Implementation Pitfalls, Teamwork & Verification (Final Checklist)

### 1. Code Logic & Technical Guardrails
* **Coordinate Normalization Formulas:** Keep all bounding box center, width, height, and keypoint coordinates normalized relative to full image bounds ($0.0$ to $1.0$).
  $$\text{CX} = \frac{x_{center}}{W_{img}}, \quad \text{CY} = \frac{y_{center}}{H_{img}}$$
  $$\text{W} = \frac{\text{width}}{W_{img}}, \quad \text{H} = \frac{\text{height}}{H_{img}}$$
* **Guarding Against Boundary Overflows:** Use `min(max(value, 0.0), 1.0)` in your script to clip coordinates safely within the image limits.
* **Floating-Point Precision:** Round all normalized float outputs to exactly **6 decimal places** to prevent file-bloat.
* **Compact Exporting:** Do not use pretty-printing options. Each image record must occupy **exactly one unbroken line** ending with a Unix newline (`\n`).

### 2. Communication Rules (Don't Guess, Just Ask!)
* ⚠️ **CRITICAL TEAMWORK RULE:** If you encounter any edge cases in your specific dataset that are not covered in this guide, or if you are even slightly confused about bounding box conversions or keypoint visibility, **reach out to other team members or Danil and ASK immediately!** Do **NOT** try to guess or improvise on your own. A single formatted line with wrong class indices or inverted visibility flags will corrupt the merged data pool and force us to redo everything from scratch.

### 3. Sanity Check & Dry-Run Training (Verification)
1. Follow **Richard's standard instructions** to reserve a GPU slot on our workstation cluster.
2. Launch a short **dry-run training** loop using your converted source NDJSON for a small number of epochs (e.g., **20 epochs**).
3. Monitor the initial logs: check if the bounding box loss ($box\_loss$) and pose loss ($pose\_loss$) are actively decreasing, and verify that the model is genuinely learning without throwing NaN errors.
4. If everything runs smoothly for 20 epochs, then run for 100 epochs and fulfill the [Milestones' template](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/tree/main/Guidelines-Coordination/G2-individual-milestones). Your dataset conversion is officially validated once you submit this Milestones' template by **June 6th at 9:00 AM**!
