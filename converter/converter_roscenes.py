import json
import sys
from pathlib import Path

# Add the parent converter directory to the system path to allow proper imports
sys.path.append(str(Path(__file__).resolve().parent))

from roscenes_formatting.dataset import RoScenesDatasetBuilder
from header_builder import build_dataset_header

# Create output folder following Mo's Case C structure
output_dir = Path("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/roscenes")
output_dir.mkdir(parents=True, exist_ok=True)
output_index_file = output_dir / "roscenes_infraside.ndjson"

builder = RoScenesDatasetBuilder()

# Write the dataset header and the converted image annotations
with output_index_file.open("w") as out_f:
    out_f.write(json.dumps(build_dataset_header()))
    out_f.write("\n")
    builder.write_dataset(out_f)