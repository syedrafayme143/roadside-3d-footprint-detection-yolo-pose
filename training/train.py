import comet_ml
from ultralytics import YOLO

# USES CONDA ENV CALLED ultra
# for your purposes, clone ultra!

comet_ml.login(project_name="3d-obj-detection", api_key='VByctJB3qF1p6jTBLYj0dDSGX')
# ~/.config/Ultralytics/settings.json 

# Load a model
model = YOLO("yolo26n-pose.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.train(data="/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/virtual_dataset/yolopose_3d_zod.ndjson",
    epochs=100,
    imgsz=640,
    device='cuda',
    box=2.5,
    pose=15,

    project="3d-obj-detection",
    batch=32,
    # batch=0.8,
    # save_period=1,
    # save_json=True,
    )

results = model.val()
