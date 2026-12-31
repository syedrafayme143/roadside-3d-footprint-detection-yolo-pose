from pathlib import Path

# Paths to the raw V2X-Seq dataset
V2X_SEQ_ROOT = Path("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/V2X-Seq")
INFRA_BASE_DIR = V2X_SEQ_ROOT / "extracted" / "V2X-Seq-SPD" / "infrastructure-side"
VEHICLE_BASE_DIR = V2X_SEQ_ROOT / "extracted" / "V2X-Seq-SPD" / "vehicle-side"

SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1