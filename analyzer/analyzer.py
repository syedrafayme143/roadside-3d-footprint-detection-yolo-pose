import json
import csv
from pathlib import Path


def process_ndjson(ndjson_path: str):
    ndjson_path = Path(ndjson_path)

    dataset_name = "unknown"
    class_names = {}

    rows = []

    with open(ndjson_path, "r") as f:
        for line in f:
            record = json.loads(line)

            if record["type"] == "dataset":
                dataset_name = record.get("name", "unknown")
                class_names = {
                    int(k): v
                    for k, v in record.get("class_names", {}).items()
                }

            elif record["type"] == "image":
                image_file = record["file"]

                annotations = record.get("annotations", {}).get("pose", [])

                # Count all classes in a single pass
                class_counts = {
                    class_name: 0
                    for class_name in class_names.values()
                }

                for obj in annotations:
                    cls_id = int(obj[0])

                    if cls_id in class_names:
                        class_counts[class_names[cls_id]] += 1

                row = {
                    "Dataset": dataset_name,
                    "Sequence": 'unknown',
                    "Camera": 'front',
                    "Frame": 'unknown',
                    "Label File Name": Path(image_file).name,
                    **class_counts,
                }

                rows.append(row)

    # Sort descending by pedestrian + cyclist count
    rows.sort(
        key=lambda r: r["bike"] + r["pedestrian"],
        reverse=True,
    )

    fieldnames = [
        "Dataset",
        "Sequence",
        "Camera",
        "Frame",
        "Label File Name",
        *class_names.values(),
    ]

    output_csv = ndjson_path.with_suffix(".csv")

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {output_csv}")


if __name__ == "__main__":
    ndjson_path = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/zod/zod_carside.ndjson"
    process_ndjson(ndjson_path)
