"""
Run the optimized training pipeline
"""
import os
import subprocess

def setup_environment():
    """Install required packages"""
    packages = [
        "torch",
        "torchvision",
        "wandb",
        "ultralytics",
        "albumentations",
        "PyYAML"
    ]
    
    for package in packages:
        subprocess.run(["pip", "install", "-U", package])

def main():
    """Run the training pipeline"""
    print("Setting up environment...")
    setup_environment()
    
    print("\nPreparing training environment...")
    subprocess.run(["python", "prepare_training.py"])
    
    print("\nStarting optimized training...")
    subprocess.run(["python", "train_optimized.py"])

if __name__ == "__main__":
    main()