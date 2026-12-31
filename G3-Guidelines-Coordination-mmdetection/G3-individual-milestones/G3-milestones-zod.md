# Individual Milestones - G3 [ZOD]
## Author: Danil Afanasyev

## Key Milestones

The following information regarding your converted point cloud files we would like to document. Each item must be documented with relevant code, pictures. The first steps 0. are purely common guidelines.

- [x] 0. Used correct conda env /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/environments/goal3env
- [x] 0. Common directory to converted files
- [x] 0. Used correct class naming
- [x] 1. Confirm your labels are in LiDAR coordinates and Including Ground Plane Estimatation
- [x] 2. Convert labels to mmdetection format and Including Ground Plane Estimatation
- [x] 3. Complete a visualization check of your converted files
- [x] 4.Complied with the deadline
---
## 0. Due to further compability of our converted files, use this conda environment
It is a requirement that you use this conda environment to generate your files, otherwise there will be compability issues in the training.
```
#installation of any new libraries is not allowed but of course use this env, don't use yours due to compability issues later on
conda activate /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/environments/goal3env
```
> To be able to process ZOD dataset, I needed to install a dedicated cli, which is forbidden for given environment. As a workaround, I cloned my existing zod env and downgraded numpy to the version which was used in goal3env.
---
## 0. Save your directory containing the three folders from step 2.
Save it to this path:
```
/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/zod_gp
#note that is the name of your DATASET_gp
##gp stands for ground plane estimated files
```
---
## 0. Follow this class naming convention in converted txt annotations
Use this class naming convention (including capital letters): `Car, Truck, Cyclist, Pedestrian, Bus`

Copy and paste below example of labels for each class, once step 2. is done.
```
HERE YOUR EXAMPLE
```

Use the following naming convention:
```
zod_000000.bin
zod_000000.txt
```
---
## 1. Labels are in LiDAR coordinates and Including Ground Plane Estimatation
Include documentation demonstrating that the labels are in LiDAR coordinates. If they are currently in camera sensor coordinates, you must perform and document the correct coordinate transformation calculations.

> Axes: Red - X, blue - Y, yellow - Z. The frontal side is highlighted by red edges.

![Sample 1](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/G3-Guidelines-Coordination-mmdetection/assets/dan_assets/sample_1.png)

---

## 2. Converted labels and LiDAR files to mmdetection format and Including Ground Plane Estimatation 
Each frame must follow this naming convention: `DATASETNAME_000001.txt`.

**Output format (mmdet3d basic) for labels:** `x y z dx dy dz yaw category_name` (LiDAR/radar frame, one box per line).

The LiDAR data must be in `.bin` format (please convert it if it is not already).

**Directory structure:** The produced structure should be saved at `/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/convertedDatasets`:

```
├── data
│   ├── DATASETNAME #TODO :) -create new directory
│   │   ├── ImageSets
│   │   │   ├── train.txt
│   │   │   ├── val.txt
│   │   ├── points (symlinks or copies of .bin files)
│   │   │   ├── YOURDATASETNAME_000000.bin #important because later we will merge it to the same folder
│   │   │   ├── YOURDATASETNAME_000001.bin #important because later we will merge it to the same folder
│   │   │   ├── ...
│   │   ├── labels (converted label files in correct format columns)
│   │   │   ├── YOURDATASETNAME_000000.txt #important because later we will merge it to the same folder
│   │   │   ├── YOURDATASETNAME_000001.txt #important because later we will merge it to the same folder
│   │   │   ├── ...
```

> Axes: Red - X, blue - Y, yellow - Z. The frontal side is highlighted by red edges.

![Sample 2](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/G3-Guidelines-Coordination-mmdetection/assets/dan_assets/sample_2.png)
---
## 3. Visualisation Check of your converted files vs visualisation of LiDAR visualisation from Goal 1
In this final step, at least three examples of the following: 
- Ground-truth visualisation of each frame (same visualisation that you did in first month)
- Label visualisation of converted labels and bin from step 2.
  Use the following given code:
  ```
  #installation of any new libraries is not allowed but of course use this env, don't use yours due to compability issues later on
  conda activate /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/environments/goal3env
  ```
  ```
  # ZOD visualization command 
   python /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/files-builder/draw_bboxes_3d.py /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/zod_gp/points/zod_000000.bin /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/zod_gp/labels/zod_000000.txt
  ```
  ``` python
  def write_points(self, points_path, frame: ZodFrame, fov):
    try:
        lidar_frame = frame.info.get_key_lidar_frame()
        pcd = lidar_frame.read()
    except:
        return False

    lidar_points = pcd.points[:, [1,0,2]]
    lidar_points[:, 1] *= -1
    
    mask = self.get_mask(lidar_points, fov)

    points, intensity = lidar_points[mask], pcd.intensity[mask]

    points[:, 2] += SENSOR_HEIGHT

    data = np.column_stack([
        points.astype(np.float32),
        intensity.astype(np.float32)
    ])

    data.tofile(points_path)

    return True

  def extract_pose(self, box3d: Box3D, class_name):
    x, y, z = box3d.center
    l, w, h = box3d.size
    yaw, _, _ = box3d.orientation.yaw_pitch_roll

    z = z + SENSOR_HEIGHT - h/2

    return f"{y:.6f} {-1*x:.6f} {z:.6f} {l:.6f} {w:.6f} {h:.6f} {yaw - np.pi / 2:.6f} {class_name}"
  ```


## 4. Deadline TBC
We will confirm this later on depending on when we would like to finish. We will use again a poll to decide.

