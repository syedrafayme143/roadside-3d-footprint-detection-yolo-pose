import os
import sys
import time
import cv2
import torch
import argparse
from pathlib import Path
from ultralytics import YOLO

# ==============================================================================
# DEFAULT CONFIGURATIONS
# ==============================================================================
DEFAULT_MODEL_PATH = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/runs/LargeModelTrainWithPrioritization-2/weights/best.pt"
DEFAULT_SOURCE = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/lumpi-unzipped-full/Measurement3/cam/cam/10/video.mp4"
DEFAULT_OUTPUT_DIR = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/mergedDataset/Inference/results"

DEFAULT_CONF = 0.50
DEFAULT_IOU = 0.45

CLASS_COLORS = {
    0: (0, 255, 0),    
    1: (0, 0, 255),    
    2: (255, 255, 0),  
    3: (255, 0, 255),  
    4: (0, 165, 255)   
}

KPT_COLORS = {
    0: (255, 0, 0),    # Point 0: Blue
    1: (0, 255, 255),  # Point 1: Yellow
    2: (255, 0, 255),  # Point 2: Magenta
    3: (0, 100, 255)   # Point 3: Dark Orange
}

CLASS_NAMES = {
    "0": "Car",
    "1": "Pedestrian",
    "2": "Bike",
    "3": "Truck",
    "4": "Bus"
}

# ==============================================================================
# VISUALIZATION ENGINE
# ==============================================================================
def draw_predictions(frame, results, fps_text=None):
    if len(results) == 0:
        return frame
    
    result = results[0]
    boxes = result.boxes
    keypoints = result.keypoints
    
    if boxes is not None and keypoints is not None:
        for box, kpts in zip(boxes, keypoints):
            cls_id = int(box.cls[0].item())
            conf = box.conf[0].item()
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            label_name = CLASS_NAMES.get(str(cls_id), f"Class-{cls_id}")
            
            pts = kpts.xy[0].cpu().numpy() 
            
            for idx, pt in enumerate(pts):
                if idx in KPT_COLORS:
                    kpt_color = KPT_COLORS[idx]
                else:
                    kpt_color = color
                    
                x, y = int(pt[0]), int(pt[1])
                if x > 0 and y > 0:
                    cv2.circle(frame, (x, y), 6, kpt_color, -1)
            
            if len(pts) >= 4:
                for i in range(4):
                    pt1 = (int(pts[i][0]), int(pts[i][1]))
                    pt2 = (int(pts[(i + 1) % 4][0]), int(pts[(i + 1) % 4][1]))
                    if pt1[0] > 0 and pt2[0] > 0:
                        cv2.line(frame, pt1, pt2, color, 2)

            if box.xyxy is not None:
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1 = int(xyxy[0]), int(xyxy[1])
                
                text = f"{label_name} {conf:.2f}"
                cv2.putText(frame, text, (x1, max(y1 - 10, 20)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), color, 1)

    if fps_text:
        cv2.putText(frame, f"FPS: {fps_text}", (20, frame.shape[0] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        
    return frame

# ==============================================================================
# PIPELINE EXECUTION
# ==============================================================================
def run_inference(model_path, source, output_dir, conf_thres, iou_thres):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading YOLO Model from: {model_path} on [{device.upper()}]")
    print(f"Confidence Threshold: {conf_thres} | IoU Threshold: {iou_thres}")
    model = YOLO(model_path).to(device)
    
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.isdir(source):
        print(f"Processing directory source: {source}")
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        img_files = [f for f in os.listdir(source) if f.lower().endswith(valid_extensions)]
        
        if not img_files:
            print("No valid images found in the target folder.")
            return
            
        print(f"Found {len(img_files)} images to process...")
        for img_name in img_files:
            img_path = os.path.join(source, img_name)
            frame = cv2.imread(img_path)
            
            t_start = time.time()
            results = model(frame, verbose=False, device=device, conf=conf_thres, iou=iou_thres)
            latency = time.time() - t_start
            fps = 1.0 / latency if latency > 0 else 0
            
            print(f"\n[IMAGE] Analysis for {img_name}:")
            print(f"  -> Processed at {fps:.2f} FPS ({latency*1000:.1f}ms latency)")
            if len(results) > 0 and results[0].boxes is not None:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item())
                    conf = box.conf[0].item()
                    name = CLASS_NAMES.get(str(cls_id), f"Class-{cls_id}")
                    print(f"     - Detected: {name:12:s} | Confidence: {conf*100:.1f}%")
            
            processed_frame = draw_predictions(frame, results)
            out_path = os.path.join(output_dir, f"out_{img_name}")
            cv2.imwrite(out_path, processed_frame)
            
    elif os.path.isfile(source) and source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
        print(f"Processing single image: {source}")
        frame = cv2.imread(source)
        t_start = time.time()
        results = model(frame, verbose=False, device=device, conf=conf_thres, iou=iou_thres)
        latency = time.time() - t_start
        fps = 1.0 / latency if latency > 0 else 0
        
        print(f"\n[IMAGE] Metrics: Overall Speed {fps:.2f} FPS")
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0].item())
                conf = box.conf[0].item()
                print(f"  - Found: {CLASS_NAMES.get(str(cls_id), str(cls_id))} with Conf: {conf:.4f}")
                
        processed_frame = draw_predictions(frame, results)
        out_path = os.path.join(output_dir, f"out_{os.path.basename(source)}")
        cv2.imwrite(out_path, processed_frame)
        print(f"Saved output image to: {out_path}")

    else:
        print(f"Opening Video/Stream Source: {source}")
        src = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(src)
        
        if not cap.isOpened():
            print(f"Error: Could not open stream source: {source}")
            return
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if orig_fps <= 0 or orig_fps > 100: 
            orig_fps = 30
        
        is_file = total_frames > 0
        
        if is_file:
            print(f"-> Target Video Metadata: Total Frames = {total_frames} | Original FPS = {orig_fps:.1f}")
        else:
            print("-> Input is a Live Network Stream (RTSP/Webcam). ETA not available.")

        video_name_without_ext = Path(source).stem
        out_video_filename = f"{video_name_without_ext}_Processed.mp4"
        out_video_path = os.path.join(output_dir, out_video_filename)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(out_video_path, fourcc, orig_fps, (width, height))
        
        print("\nProcessing stream. Press 'Ctrl + C' to stop safely at any time...")
        frame_idx = 0
        start_pipeline_time = time.time()
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                t_start = time.time()
                results = model(frame, verbose=False, device=device, conf=conf_thres, iou=iou_thres)
                latency = time.time() - t_start
                fps_val = 1.0 / latency if latency > 0 else 0
                
                fps_str = f"{fps_val:.1f}"
                processed_frame = draw_predictions(frame, results, fps_text=fps_str)
                out_writer.write(processed_frame)
                
                frame_idx += 1
                
                if is_file and frame_idx % 10 == 0:
                    frames_left = total_frames - frame_idx
                    avg_speed = frame_idx / (time.time() - start_pipeline_time)
                    eta_seconds = frames_left / avg_speed if avg_speed > 0 else 0
                    
                    eta_mins = int(eta_seconds // 60)
                    eta_secs = int(eta_seconds % 60)
                    progress_pct = (frame_idx / total_frames) * 100
                    
                    sys.stdout.write(
                        f"\rProgress: {progress_pct:.1f}% ({frame_idx}/{total_frames}) | "
                        f"Speed: {fps_str} FPS | ETA: {eta_mins:02d}m {eta_secs:02d}s"
                    )
                    sys.stdout.flush()
                elif not is_file and frame_idx % 30 == 0:
                    print(f"Processed {frame_idx} stream frames... Live Speed: {fps_str} FPS")
                    
        except KeyboardInterrupt:
            print("\n\n[WARNING] Process interrupted by user (Ctrl+C). Saving processed frames...")
        finally:
            cap.release()
            out_writer.release()
            print(f"\nFinished stream encoding. Output video safely saved to: {out_video_path}")

# ==============================================================================
# CLI ARGUMENT HANDLING
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Universal Roadside 3D Object Detector Inference Pipeline.\n"
                    "Supports Folders, Video Files, Image Files, and live RTSP network streams.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument("-m", "--model", type=str, default=DEFAULT_MODEL_PATH,
                        help=f"Path to the trained YOLO weights (.pt).\nDefault: {DEFAULT_MODEL_PATH}")
    
    parser.add_argument("-s", "--source", type=str, default=DEFAULT_SOURCE,
                        help=f"Input Source for prediction. Can be:\n"
                             f" - A path to a folder containing images\n"
                             f" - A single image file path (.png, .jpg)\n"
                             f" - A video file path (.mp4, .avi)\n"
                             f" - An RTSP stream URL\n"
                             f"Default: {DEFAULT_SOURCE}")
    
    parser.add_argument("-o", "--output", type=str, default=DEFAULT_OUTPUT_DIR,
                        help=f"Directory path where processed outputs will be saved.\nDefault: {DEFAULT_OUTPUT_DIR}")
                        
    parser.add_argument("-c", "--conf", type=float, default=DEFAULT_CONF,
                        help=f"Confidence threshold filtering predictions (0.0 to 1.0).\nDefault: {DEFAULT_CONF}")
                        
    parser.add_argument("-i", "--iou", type=float, default=DEFAULT_IOU,
                        help=f"Intersection over Union (IoU) threshold for NMS pooling.\nDefault: {DEFAULT_IOU}")

    args = parser.parse_args()
    
    run_inference(
        model_path=args.model, 
        source=args.source, 
        output_dir=args.output,
        conf_thres=args.conf,
        iou_thres=args.iou
    )