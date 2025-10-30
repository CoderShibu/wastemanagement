"""
Advanced YOLO training script with ML optimizations
"""
import os
import torch
import yaml
import wandb
import optuna
from pathlib import Path
from yolo_config import YOLOConfig
from waste_yolo_dataset import WasteYOLODataset
import albumentations as A
from torch.utils.data import WeightedRandomSampler
import numpy as np
from sklearn.model_selection import StratifiedKFold
import argparse

def create_advanced_transforms():
    """Create advanced augmentation pipeline"""
    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.5),
            A.GridDistortion(p=0.5),
            A.OpticalDistortion(distort_limit=1.0, shift_limit=0.5, p=0.5),
        ], p=0.3),
        A.OneOf([
            A.GaussNoise(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.RandomGamma(p=0.5),
        ], p=0.3),
        A.OneOf([
            A.Blur(blur_limit=3, p=0.5),
            A.MedianBlur(blur_limit=3, p=0.5),
            A.MotionBlur(blur_limit=3, p=0.5),
        ], p=0.3),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

def create_sampler(dataset):
    """Create weighted sampler to handle class imbalance"""
    labels = [label[0] for _, label in dataset]
    class_counts = np.bincount(labels)
    class_weights = 1. / torch.tensor(class_counts, dtype=torch.float)
    weights = [class_weights[label] for label in labels]
    sampler = WeightedRandomSampler(weights, len(weights))
    return sampler

def objective(trial):
    """Optuna objective for hyperparameter optimization"""
    config = YOLOConfig()
    
    # Hyperparameters to optimize
    config.lr0 = trial.suggest_float('lr0', 1e-5, 1e-1, log=True)
    config.momentum = trial.suggest_float('momentum', 0.8, 0.99)
    config.weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
    config.batch_size = trial.suggest_categorical('batch_size', [8, 16, 32])
    
    # Train with these hyperparameters
    val_map = train_fold(config, fold=0, num_folds=5)
    
    return val_map

def train_fold(config, fold, num_folds):
    """Train a single fold"""
    # Load dataset
    full_dataset = WasteYOLODataset(
        json_file=config.train_path,
        img_dir=config.data_dir,
        img_size=config.img_size,
        transform=create_advanced_transforms()
    )
    
    # Create fold indices
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    labels = [label[0] for _, label in full_dataset]
    train_idx, val_idx = list(skf.split(np.zeros(len(labels)), labels))[fold]
    
    # Create samplers
    train_sampler = WeightedRandomSampler(
        weights=[1/labels.count(l) for l in labels],
        num_samples=len(labels),
        replacement=True
    )
    
    # Initialize wandb
    run = wandb.init(
        project="waste-detection",
        name=f"fold_{fold}",
        config=vars(config),
        reinit=True
    )
    
    # Create data.yaml file for YOLOv5
    data_dict = {
        'train': config.train_path,
        'val': config.val_path,
        'nc': config.nc,
        'names': ['waste']  # Binary classification
    }
    
    with open('data.yaml', 'w') as f:
        yaml.dump(data_dict, f)
    
    # Create model
    model = torch.hub.load('ultralytics/yolov5', config.model_type)
    
    # Set training hyperparameters
    hyp = {
        'lr0': config.lr0,
        'momentum': config.momentum,
        'weight_decay': config.weight_decay,
        'hsv_h': config.hsv_h,
        'hsv_s': config.hsv_s,
        'hsv_v': config.hsv_v,
        'degrees': config.degrees,
        'translate': config.translate,
        'scale': config.scale,
        'shear': config.shear,
        'perspective': config.perspective,
        'flipud': config.flipud,
        'fliplr': config.fliplr,
        'mosaic': config.mosaic,
        'mixup': config.mixup,
        'copy_paste': 0.3,  # Additional augmentation
        'anchor_t': 4.0,  # Anchor threshold
        'cls_pw': 1.0,  # Cls BCELoss positive weight
        'obj_pw': 1.0,  # Obj BCELoss positive weight
        'label_smoothing': 0.1  # Label smoothing epsilon
    }
    
    # Train model
    results = model.train(
        data='data.yaml',
        epochs=config.epochs,
        batch_size=config.batch_size,
        imgsz=config.img_size,
        hyp=hyp,
        device=opt.device,
        workers=opt.workers,
        project='waste-detection',
        name=f'fold_{fold}',
        exist_ok=True,
        pretrained=True,
        freeze=[],  # No freezing for transfer learning
        optimizer='Adam',  # Use Adam optimizer
        cos_lr=True,  # Use cosine learning rate scheduling
        sync_bn=True,  # Sync BatchNorm for better training
        amp=True,  # Use automatic mixed precision
        multi_scale=True,  # Use multi-scale training
        quad=True,  # Use rectangular training
        noautoanchor=False,  # Enable auto-anchor
        noplots=False,  # Enable plotting
        noval=False,  # Enable validation
        nosave=False,  # Enable saving
        plots=True,  # Enable plots
        save_period=1  # Save every epoch
    )
    
    # Log metrics to wandb
    wandb.log({
        "mAP": results[0],
        "precision": results[1],
        "recall": results[2],
        "f1": results[3]
    })
    
    # Save model
    model.save(f'yolov5_waste_fold_{fold}.pt')
    wandb.save(f'yolov5_waste_fold_{fold}.pt')
    
    run.finish()
    
    return results[0]  # Return mAP for hyperparameter optimization

def train(opt):
    """Main training function with cross-validation and hyperparameter optimization"""
    # Initialize wandb
    wandb.init(project="waste-detection")
    
    # Create base configuration
    config = YOLOConfig()
    
    # Optimize hyperparameters
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=opt.trials)
    
    # Use best hyperparameters
    best_params = study.best_params
    config.lr0 = best_params['lr0']
    config.momentum = best_params['momentum']
    config.weight_decay = best_params['weight_decay']
    config.batch_size = best_params['batch_size']
    
    # Train K-fold models
    val_maps = []
    for fold in range(opt.folds):
        val_map = train_fold(config, fold, opt.folds)
        val_maps.append(val_map)
    
    # Create ensemble model
    ensemble_weights = []
    for fold in range(opt.folds):
        model = torch.hub.load('ultralytics/yolov5', config.model_type)
        model.load_state_dict(torch.load(f'yolov5_waste_fold_{fold}.pt'))
        ensemble_weights.append(model.state_dict())
    
    # Average weights
    avg_weights = {}
    for key in ensemble_weights[0].keys():
        avg_weights[key] = sum(w[key] for w in ensemble_weights) / len(ensemble_weights)
    
    # Save ensemble model
    final_model = torch.hub.load('ultralytics/yolov5', config.model_type)
    final_model.load_state_dict(avg_weights)
    final_model.save('yolov5_waste_ensemble.pt')
    
    # Log final results
    wandb.log({
        "final_map": np.mean(val_maps),
        "map_std": np.std(val_maps)
    })
    
    print(f"Training completed. Final mAP: {np.mean(val_maps):.4f} ± {np.std(val_maps):.4f}")

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--batch-size', type=int, default=16, help='batch size')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--workers', type=int, default=8, help='number of workers')
    parser.add_argument('--trials', type=int, default=20, help='number of optimization trials')
    parser.add_argument('--folds', type=int, default=5, help='number of cross-validation folds')
    return parser.parse_args()

if __name__ == '__main__':
    opt = parse_opt()
    train(opt)