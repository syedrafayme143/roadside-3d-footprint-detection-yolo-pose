import os
import torch
from ultralytics import YOLO

# ==============================================================================
# CONFIGURATIONS
# ==============================================================================

DATASET_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset"

# Mode configuration
IS_TEST_MODE = False  # Set to True for test run, False for main training

# Pretrained model paths
#PRETRAINED_BEST_MODEL = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/runs/weights/best.pt"

# Model names used ONLY if pretrained model does not exist
TEST_MODEL_NAME = "yolo26n-pose.pt"  
MAIN_MODEL_NAME = "yolo26l-pose.pt"  

# Training Hyperparameters
EPOCHS = 150
IMAGE_SIZE = 640
BATCH_SIZE = 16 

# ==============================================================================
# EXECUTION ENGINE
# ==============================================================================
def run_training():
    # 1. Determine file name based on the active mode
    if IS_TEST_MODE:
        dataset_filename = "testMerged.ndjson"
        SelectedModel = TEST_MODEL_NAME
        print("Running in TEST MODE...")
    else:
        #dataset_filename = "finalMerged.ndjson"
        dataset_filename = "finalMergedPrioritizedCorrectedImages.ndjson"
        SelectedModel = MAIN_MODEL_NAME
        print("Running in FINAL TRAINING MODE...")

    dataset_path = os.path.join(DATASET_DIR, dataset_filename)

    # 2. Verify dataset existence
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found at: {dataset_path}")

    # 3. GPU Hardware Verification
    print("Verifying hardware acceleration...")
    if torch.cuda.is_available():
        device = 0
        print(f"CUDA GPU is available. Training will run on: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("WARNING: CUDA GPU not found. Training will fallback to CPU.")

    model = YOLO(SelectedModel)

    # 5. Start Training (Outputs will stream live to the terminal)
    print(f"Starting training loop with dataset: {dataset_path}")
    model.train(
        data=dataset_path,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=device,
        plots=True,
        patience=50,  
        workers=16,

        degrees=10.0,      
        translate=0.1,      
        scale=0.6,           
        shear=5.0,             
        perspective=0.0005,  
        fliplr=0.5,           
        flipud=0.0,          
        
        hsv_h=0.015,          
        hsv_s=0.7,            
        hsv_v=0.5,             
        
        mosaic=1.0,            
        mixup=0.15,            
        close_mosaic=25,       
        cutmix=0.0,

        project="/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/runs",
        name="LargeModelTrainWithPrioritization"
    )

if __name__ == "__main__":
    run_training()