# Individual Milestones - G3 [Insert your dataset name]
## Author: Richard Jimenez

## Key Milestones

The following information regarding your converted point cloud files we would like to document. Each item must be documented with relevant code, pictures. The first steps 0. are purely common guidelines.

- [ ] 0. Used correct conda env /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/environments/goal3env
- [ ] 0. Common directory to converted files
- [ ] 0. Used correct class naming
- [ ] 1. Confirm your labels are in LiDAR coordinates and Including Ground Plane Estimatation
- [ ] 2. Convert labels to mmdetection format and Including Ground Plane Estimatation
- [ ] 3. Complete a visualization check of your converted files
- [ ] 4.Complied with the deadline
---
## 0. Due to further compability of our converted files, use this conda environment
It is a requirement that you use this conda environment to generate your files, otherwise there will be compability issues in the training.
```
#installation of any new libraries is not allowed but of course use this env, don't use yours due to compability issues later on
conda activate /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/environments/goal3env
```
---
## 0. Save your directory containing the three folders from step 2.
Save it to this path:
```
/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet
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
YOURDATASETNAME_000000.bin
YOURDATASETNAME_000001.txt
```
---
## 1. Labels are in LiDAR coordinates and Including Ground Plane Estimatation
Include documentation demonstrating that the labels are in LiDAR coordinates. If they are currently in camera sensor coordinates, you must perform and document the correct coordinate transformation calculations.
```
HERE YOUR VISUALISATION SCREENSHOT OF Bin files and drawing also the origin
```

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
```
HERE YOUR VISUALISATION SCREENSHOT OF Bin files AND drawing the converted labels and drawing also the origin 
```
---
## 3. Visualisation Check of your converted files vs visualisation of LiDAR visualisation from Goal 1
In this final step, at least three examples of the following: 
- Ground-truth visualisation of each frame (same visualisation that you did in first month)
- Label visualisation of converted labels and bin from step 2.
  Use the following given code:
  ```
  #installation of any new libraries is not allowed but of course use this env, don't use yours due to compability issues later on
  conda activate /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/environments/goal3env
  
  #for example
  python /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/files-builder/draw_bboxes_3d.py /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/v2xradar_gp/points/000000.bin /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/v2xradar_gp/labels/000000.txt

  #TODO :) add below already a the command to your case so we can easily run it later and validate it
  python /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/files-builder/draw_bboxes_3d.py PATH-TO-YOUR-FILE.bin PATH-TO-YOUR-CONVERTED-LABEL.txt

  #TODO :) add below the commands you used to get the visualisation of ground truth labels, for the same frame of your example above so we can validate it later on
  ## your env here since for ground truth visualisation, it is just the same one we used before in the first goal
  ## your command, so the path must be to dumbledore, in some cases we just did in our personal computer, so please create these files and env to dumbledore
  ```
![lumpi](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/G3-Guidelines-Coordination-mmdetection/assets/richards_assets/mmlabels_lumpi.png)
![v2xradar](https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector/blob/main/G3-Guidelines-Coordination-mmdetection/assets/richards_assets/mmlabels_v2xradar.png)
![delete those and add your example of visualisation for that converted frame]() #TODO
![delete those and add your example of ground truth visualisation for that frame]() #TODO


## 4. Deadline TBC
We will confirm this later on depending on when we would like to finish. We will use again a poll to decide.

