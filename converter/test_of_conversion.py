import asyncio
from ultralytics.data.converter import convert_ndjson_to_yolo

yaml_path = asyncio.run(convert_ndjson_to_yolo(
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/yolopose_3d.ndjson",
    "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/labels"
))
print(yaml_path)