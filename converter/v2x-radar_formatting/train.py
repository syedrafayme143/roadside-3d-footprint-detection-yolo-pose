import comet_ml
from ultralytics import YOLO
from config import NDJSON_OUT

# USES CONDA ENV CALLED ultra
# for your purposes, clone ultra!
## cloned repo /media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/environments/ultra-lumpi

comet_ml.login(project_name="3d-obj-detection-v2xradar-r", api_key='LzNxrlov6VrVWhH6ST0nEj1oy')
# ~/.config/Ultralytics/settings.json

# Load a model
model = YOLO("yolo26n-pose.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.train(
    data=NDJSON_OUT,
    epochs=100,
    imgsz=640,
    device='cuda',
    box=2.5,
    pose=15,
    batch=0.9,
)

results = model.val()