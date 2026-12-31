"""
Train YOLO-Pose on DAIR-V2X infrastructure-side.

Prerequisites:
    1. Run the converter first:
           cd Git-Repo/converter/
           python converter_dair.py

    2. Activate the ultra conda environment:
           conda activate ultra

    3. Run from Git-Repo/training/:
           python train_dair.py

Outputs go to runs/pose/train-dair-infra/ (best weights at .../weights/best.pt).
"""

import os
os.environ["COMET_DISABLE"]       = "1"
os.environ["COMET_START_ONLINE"]  = "0"

from ultralytics import YOLO

NDJSON_PATH = (
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector"
    "/ndjsonFiles/dair-v2x/dair-v2x_infraside.ndjson"
)

model = YOLO("yolo26n-pose.pt")

results = model.train(
    data=NDJSON_PATH,
    epochs=40,
    imgsz=640,
    device="cuda",
    box=2.5,
    pose=15,
    batch=0.9,
    plots=True,
    name="train-dair-infra",
)

results = model.val()
