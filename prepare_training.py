"""
Prepare and optimize environment for YOLO training
"""
import os
import torch
import shutil
from pathlib import Path
import yaml
from tqdm import tqdm

def setup_training():
    """Setup and optimize training environment"""
    print("Setting up training environment...")
    
    # Create necessary directories
    dirs = ['runs', 'data', 'weights']
    for dir in dirs:
        os.makedirs(dir, exist_ok=True)
    
    # Check CUDA availability and optimize settings
    if torch.cuda.is_available():
        # Set CUDA optimization flags
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # Print CUDA information
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
        print(f"CUDA memory cached: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")
    else:
        print("CUDA not available, using CPU")
    
    # Create YOLO dataset configuration
    data_yaml = {
        'path': str(Path('data').absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': 1,
        'names': ['waste']
    }
    
    with open('data/data.yaml', 'w') as f:
        yaml.dump(data_yaml, f, sort_keys=False)
    
    print("Training environment setup completed")

def optimize_torch_settings():
    """Optimize PyTorch settings for training"""
    # Enable TF32 on Ampere GPUs
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # Set optimal CUDA settings
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        # Optimize memory allocator
        torch.cuda.empty_cache()
        
        # Print optimization status
        print("\nPyTorch Optimization Settings:")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"TF32 allowed: {torch.backends.cuda.matmul.allow_tf32}")
        print(f"Benchmark mode: {torch.backends.cudnn.benchmark}")

if __name__ == "__main__":
    print("Preparing training environment...")
    setup_training()
    optimize_torch_settings()
    print("Setup complete! Ready for training.")