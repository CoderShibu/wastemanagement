"""
YOLO configuration for food waste detection
"""
from dataclasses import dataclass, field
from typing import List

@dataclass
class YOLOConfig:
    # Model configuration
    model_type: str = 'yolov5x'  # Using larger model for better accuracy
    img_size: int = 1024  # Increased for better small object detection
    batch_size: int = 8  # Reduced to handle larger images
    epochs: int = 150  # Increased for better convergence
    
    # Advanced training options
    multi_scale: bool = True  # Enable multi-scale training
    sync_bn: bool = True  # Synchronize batch normalization
    amp: bool = True  # Automatic mixed precision
    rect: bool = True  # Rectangular training
    
    # Dataset configuration  
    train_path: str = 'sample_data/binary_mixed_train.json'
    val_path: str = 'sample_data/binary_mixed_test.json'
    data_dir: str = 'sample_data/images'
    
    # Classes configuration
    classes: List[str] = field(default_factory=lambda: ['waste'])  # Default class
    nc: int = 1  # number of classes (food waste)
    
    # Training hyperparameters
    lr0: float = 0.001  # Reduced initial learning rate for stability
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: int = 3  # Warmup epochs
    cos_lr: bool = True  # Cosine learning rate schedule
    
    # Advanced ML parameters
    label_smoothing: float = 0.1  # Label smoothing
    cls_pw: float = 1.0  # Class positive weight
    obj_pw: float = 1.0  # Object positive weight
    fl_gamma: float = 0.0  # Focal loss gamma
    
    # Architecture optimizations
    anchors: int = 9  # Number of anchors
    anchor_t: float = 4.0  # Anchor threshold
    box: float = 0.05  # Box loss gain
    cls: float = 0.5  # Class loss gain
    obj: float = 1.0  # Object loss gain
    
    # Performance optimizations
    nbs: int = 64  # Nominal batch size
    accumulate: int = 4  # Gradient accumulation steps
    
    # Data augmentation
    hsv_h: float = 0.015  # HSV-Hue augmentation
    hsv_s: float = 0.7  # HSV-Saturation augmentation
    hsv_v: float = 0.4  # HSV-Value augmentation
    degrees: float = 0.0  # rotation (+/- deg)
    translate: float = 0.1  # translation (+/- fraction)
    scale: float = 0.5  # scale (+/- gain)
    shear: float = 0.0  # shear (+/- deg)
    perspective: float = 0.0  # perspective (+/- fraction), 0.0=disabled
    flipud: float = 0.0  # probability of flip up-down
    fliplr: float = 0.5  # probability of flip left-right
    mosaic: float = 1.0  # probability of mosaic augmentation
    mixup: float = 0.0  # probability of mixup augmentation
    
    # Real-time detection settings
    conf_thres: float = 0.25  # confidence threshold
    iou_thres: float = 0.45  # NMS IOU threshold
    max_det: int = 1000  # maximum detections per image

@dataclass
class DetectionConfig:
    min_confidence: float = 0.5  # Minimum confidence for detection
    nms_iou_threshold: float = 0.45  # NMS IoU threshold
    max_detections: int = 100  # Maximum number of detections per image
    input_width: int = 640  # Input width
    input_height: int = 640  # Input height