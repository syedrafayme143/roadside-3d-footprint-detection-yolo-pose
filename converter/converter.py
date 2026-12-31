import json
from pathlib import Path
from zod_formatting.dataset import ZODDatasetBuilder
from config import BIG_DATASET_ROOT
from header_builder import build_dataset_header

output_index_file = Path(BIG_DATASET_ROOT) / "yolopose_3d_zod.ndjson"

builder = ZODDatasetBuilder()

with output_index_file.open("w") as out_f:
    out_f.write(json.dumps(build_dataset_header()))
    out_f.write("\n")

    # write zod data
    builder.write_dataset(out_f)

    # here could be added other data


