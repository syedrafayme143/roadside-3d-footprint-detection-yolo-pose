import comet_ml
from ultralytics import YOLO

# USES CONDA ENV CALLED ultra
# for your purposes, clone ultra!

comet_ml.login(project_name="3d-obj-detection", api_key='VByctJB3qF1p6jTBLYj0dDSGX')

model = YOLO("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/runs/pose/3d-obj-detection/train-4/weights/last.pt")
model.train(resume=True)

results = model.val()
