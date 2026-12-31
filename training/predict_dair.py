"""
Run predictions using the DAIR-V2X trained model.

Update WEIGHTS_PATH to point to best.pt from your training run, then:
    conda activate ultra
    python training/predict_dair.py

Produces two prediction sets saved under runs/pose/predict-dair/:
    own-dair/   — sample DAIR-V2X infrastructure-side images
    other-zod/  — a few ZOD images (cross-dataset check)
"""

import os
os.environ["COMET_DISABLE"]      = "1"
os.environ["COMET_START_ONLINE"] = "0"

from ultralytics import YOLO

WEIGHTS_PATH = "runs/pose/train-dair-infra/weights/best.pt"

# Source images for the "own dataset" prediction
DAIR_IMAGE_DIR = (
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector"
    "/Datasets/DAIR_V2X_Extracted"
    "/cooperative-vehicle-infrastructure-infrastructure-side-image-deprecated"
    "/cooperative-vehicle-infrastructure-infrastructure-side-image"
)

# A handful of ZOD val images as the "other dataset" cross-check
ZOD_IMAGES = [
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/virtual_dataset/images/val/undist_001689_india_2020-11-20T09:41:24.113347Z.jpg",
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/virtual_dataset/images/val/undist_002305_india_2020-11-16T16:53:44.442090Z.jpg",
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/virtual_dataset/images/val/undist_002398_india_2020-11-20T09:39:11.777864Z.jpg",
]

SAVE_ROOT = (
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector"
    "/runs/pose/predict-dair"
)

model = YOLO(WEIGHTS_PATH)

print("\n[1/2] Predicting on DAIR-V2X infrastructure-side images...")
model.predict(
    source=DAIR_IMAGE_DIR,
    save=True,
    project=SAVE_ROOT,
    name="own-dair",
)

print("\n[2/2] Predicting on ZOD images (cross-dataset check)...")
model.predict(
    source=ZOD_IMAGES,
    save=True,
    project=SAVE_ROOT,
    name="other-zod",
)

print(f"\nDone. Results saved to {SAVE_ROOT}/")
