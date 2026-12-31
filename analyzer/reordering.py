import json
from pathlib import Path


def reorder_ndjson(ndjson_path: str):
    ndjson_path = Path(ndjson_path)

    with open(ndjson_path, "r") as f:
        dataset_line = json.loads(next(f))  # first line guaranteed dataset
        image_rows = [json.loads(line) for line in f]

    class_names = {
        int(k): v for k, v in dataset_line.get("class_names", {}).items()
    }

    def count_ped_bike(record):
        anns = record.get("annotations", {}).get("pose", [])

        counts = {name: 0 for name in class_names.values()}

        for obj in anns:
            cls = int(obj[0])
            if cls in class_names:
                counts[class_names[cls]] += 1

        return counts.get("pedestrian", 0) + counts.get("bike", 0)

    # sort images by (ped + bike) desc
    image_rows.sort(key=count_ped_bike, reverse=True)

    out_path = ndjson_path.with_suffix(".sorted.ndjson")

    with open(out_path, "w") as f:
        f.write(json.dumps(dataset_line) + "\n")
        for row in image_rows:
            f.write(json.dumps(row) + "\n")

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    ndjson_path = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/ndjsonFiles/zod/zod_carside.ndjson"
    reorder_ndjson(ndjson_path)