from pathlib import Path

# Raw database split path
ROSCENES_VAL_DIR = Path("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/RoScenes/roscenes_final_validation")

# Allowed splits containing complete Dumbledore directories
ALLOWED_SPLITS = [
    "night_split_validation_difficulty_mixed_ambience_day",
    "s001_split_validation_difficulty_mixed_ambience_day"
]

# Randomization seed and target distribution counts
SEED = 42
TARGET_IMAGE_COUNT = 10000
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
