"""
Real-time waste detection using YOLOv5
"""
import os
import torch
import torchvision
import numpy as np
import streamlit as st
from PIL import Image
import torch.nn as nn
from yolo_config import DetectionConfig
import cv2

def load_model(model_path):
    """Load YOLOv5 model"""
    if not os.path.exists(model_path):
        st.error("Model not found! Please train the model first.")
        return None
        
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path)
    model.eval()
    return model

def process_frame(frame, model, config=DetectionConfig()):
    """Process a single frame/image"""
    # Resize and convert to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    
    # Run inference
    results = model(img, size=config.input_width)
    
    # Filter detections based on confidence
    results.xyxy[0] = results.xyxy[0][results.xyxy[0][:, 4] > config.min_confidence]
    
    # Apply NMS
    keep = torchvision.ops.nms(
        boxes=results.xyxy[0][:, :4],
        scores=results.xyxy[0][:, 4],
        iou_threshold=config.nms_iou_threshold
    )
    results.xyxy[0] = results.xyxy[0][keep]
    
    # Limit number of detections
    if len(results.xyxy[0]) > config.max_detections:
        results.xyxy[0] = results.xyxy[0][:config.max_detections]
    
    return results

def draw_detections(frame, detections):
    """Draw bounding boxes and labels on frame"""
    for *xyxy, conf, cls in detections.xyxy[0]:
        # Convert coordinates to integers
        x1, y1, x2, y2 = map(int, xyxy)
        
        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Add label with confidence
        label = f'Waste {conf:.2f}'
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return frame

def main():
    st.set_page_config(page_title="Real-time Waste Detection", layout="wide")
    st.title("Real-time Waste Detection")
    
    # Load model
    model = load_model("yolov5_waste.pt")
    if model is None:
        st.stop()
    
    # Detection settings
    st.sidebar.header("Detection Settings")
    confidence = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    iou = st.sidebar.slider("IoU Threshold", 0.0, 1.0, 0.45, 0.05)
    
    config = DetectionConfig(
        min_confidence=confidence,
        nms_iou_threshold=iou
    )
    
    # Video capture
    st.header("Camera Feed")
    video_placeholder = st.empty()
    
    cap = cv2.VideoCapture(0)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to get frame from camera")
                break
            
            # Process frame
            results = process_frame(frame, model, config)
            
            # Draw detections
            frame_with_detections = draw_detections(frame.copy(), results)
            
            # Convert BGR to RGB for display
            rgb_frame = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2RGB)
            
            # Display frame
            video_placeholder.image(rgb_frame, channels="RGB", use_column_width=True)
            
    finally:
        cap.release()

if __name__ == "__main__":
    main()