DAIR_ROOT = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/DAIR_V2X_Extracted"

# ── Infrastructure-side ────────────────────────────────────────────────────
INFRA_ROOT = f"{DAIR_ROOT}/cooperative-vehicle-infrastructure/infrastructure-side"
INFRA_IMAGE_DIR = (
    f"{DAIR_ROOT}/cooperative-vehicle-infrastructure-infrastructure-side-image-deprecated"
    f"/cooperative-vehicle-infrastructure-infrastructure-side-image"
)

# ── Vehicle-side ───────────────────────────────────────────────────────────
VEHICLE_ROOT = f"{DAIR_ROOT}/cooperative-vehicle-infrastructure/vehicle-side"
VEHICLE_IMAGE_DIR = f"{DAIR_ROOT}/cooperative-vehicle-infrastructure-vehicle-side-image"
# Vehicle-side camera_intrinsic JSONs have no width/height field; all images are 1920×1080
VEHICLE_IMAGE_WIDTH  = 1920
VEHICLE_IMAGE_HEIGHT = 1080

# ── Output ─────────────────────────────────────────────────────────────────
NDJSON_DIR = (
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector"
    "/ndjsonFiles/dair-v2x"
)

# ── Split (80 / 10 / 10, randomised) ──────────────────────────────────────
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
# TEST_RATIO  = remaining frames
SEED = 42

MAX_POSES = 50

# ── Universal 5-class mapping (Guidelines-Coordination/README.md §3) ───────
# 0=car  1=pedestrian  2=bike  3=trucks  4=buses
CLASS_MAP = {
    "Car":          0,
    "Van":          0,   # small van < 6 m → car
    "Pedestrian":   1,
    "Cyclist":      2,   # bicycle + rider
    "Motorcyclist": 2,   # motorcycle + rider
    "Truck":        3,
    "Bus":          4,
    # Tricyclist, Barrowlist, TrafficCone → not in our 5 classes, skipped
}
