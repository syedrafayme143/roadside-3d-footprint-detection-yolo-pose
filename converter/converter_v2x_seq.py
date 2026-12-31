import json
import sys
from pathlib import Path

# Add the parent converter directory to the system path to allow proper imports
sys.path.append(str(Path(__file__).resolve().parent))

from v2x_seq_formatting.dataset import V2XSeqDatasetBuilder

# Create output folder following Mo's Case A structure (both perspectives)
output_dir = Path("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/v2x-seq")
output_dir.mkdir(parents=True, exist_ok=True)

output_infra = output_dir / "v2x-seq_infraside.ndjson"
output_car = output_dir / "v2x-seq_carside.ndjson"

builder = V2XSeqDatasetBuilder()

# Correct official header required by verification guidelines
official_header = {
    "type": "dataset",
    "task": "pose",
    "name": "Universal_Roadside_3D_Detector",
    "description": "4-point bottom-cube pose estimation for roadside traffic monitoring",
    "url": "https://github.com/Group006-SuSe26/Universal-Roadside-3D-Object-Detector",
    "class_names": {"0": "car", "1": "pedestrian", "2": "bike", "3": "Trucks", "4": "Buses"},
    "kpt_shape": [4, 3],
    "bytes": 0,
    "version": 0,
    "created_at": "2026-05-05T00:00:00Z",
    "updated_at": "2026-05-05T00:00:00Z"
}

# --- COMMENTED OUT TO PROTECT THE CURRENTLY RUNNING INFRA TRAINING ---
# Run and save the infrastructure-side dataset
# with output_infra.open("w") as out_f:
#     out_f.write(json.dumps(official_header))
#     out_f.write("\n")
#     builder.write_dataset_infra(out_f)

# Run and save the car-side dataset
with output_car.open("w") as out_f:
    out_f.write(json.dumps(official_header))
    out_f.write("\n")
    builder.write_dataset_car(out_f)