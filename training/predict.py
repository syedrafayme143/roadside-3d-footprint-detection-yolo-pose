from ultralytics import YOLO
from PIL import Image

model = YOLO("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/runs/pose/3d-obj-detection/train-4/weights/best.pt")

# im1 = Image.open("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/virtual_dataset/images/val/1732632692579.jpg")
paths = [
    # '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/virtual_dataset/images/val/undist_003224_india_2020-11-20T09:39:07.444503Z.jpg',
    # '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/lumpi-unzipped/Measurement0/cam/cam/8/frames/frame_0000025.jpg',
    # '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/DAIR_V2X_Extracted/cooperative-vehicle-infrastructure-vehicle-side-image/000002.jpg',
    # '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/DAIR_V2X_Extracted/cooperative-vehicle-infrastructure-infrastructure-side-image-deprecated/cooperative-vehicle-infrastructure-infrastructure-side-image/000028.jpg',
    # '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/V2X-Radar/V2X-Radar-C/test/2024-05-13-15-52-17/-1/00000_camera1.jpg',
    # '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/v2xReal/extracted_data/2023-03-17-16-11-12_2_1/1/000000_cam4.jpeg',
    # '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/v2xReal/extracted_data/2023-03-23-15-39-40_3_0/-1/000000_cam1.jpeg',
    '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/lumpi-unzipped/Measurement0/cam/cam/8/video.mp4'
]
results = model.predict(source=paths, save=True,project='/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/runs/pose/3d-obj-detection/train-4')
