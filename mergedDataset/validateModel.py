from ultralytics import YOLO

model = YOLO("/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/runs/LargeModelTrainWithPrioritization-2/weights/best.pt")

model.val(
    imgsz=640,
    split='test',

    project="/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/runs/LargeModelTrainWithPrioritization-2",
    name="Test",
    exist_ok=True,     
    

    plots=True,       
    save_json=True,  
    save_txt=True,    
    save_conf=True,  
    save_hybrid=True  
)