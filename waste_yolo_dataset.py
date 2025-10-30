"""
Dataset utilities for YOLO training
"""
import os
import torch
import json
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path

class WasteYOLODataset(Dataset):
    def __init__(self, json_file, img_dir, img_size=640, augment=False):
        """
        Args:
            json_file (str): Path to COCO format annotation file
            img_dir (str): Directory with images
            img_size (int): Input image size
            augment (bool): Whether to apply data augmentation
        """
        self.img_size = img_size
        self.augment = augment
        self.img_dir = img_dir
        
        # Load annotations
        with open(json_file) as f:
            self.data = json.load(f)
        
        # Create image_id to annotations mapping
        self.img_to_anns = {}
        for ann in self.data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)
        
        # Get list of all images
        self.images = self.data['images']
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        img_info = self.images[idx]
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        img = Image.open(img_path).convert('RGB')
        
        # Get image dimensions
        width = img_info['width']
        height = img_info['height']
        
        # Get annotations
        anns = self.img_to_anns.get(img_info['id'], [])
        
        # Convert annotations to YOLO format
        labels = []
        for ann in anns:
            bbox = ann['bbox']  # [x, y, width, height]
            
            # Convert to YOLO format (normalized coordinates)
            x_center = (bbox[0] + bbox[2]/2) / width
            y_center = (bbox[1] + bbox[3]/2) / height
            box_width = bbox[2] / width
            box_height = bbox[3] / height
            
            # Add class label (always 0 for binary waste detection)
            labels.append([0, x_center, y_center, box_width, box_height])
        
        labels = torch.tensor(labels)
        
        # Resize and pad image to square
        img = self._resize_and_pad(img)
        
        # Convert to tensor and normalize
        img = torch.FloatTensor(np.array(img)) / 255.0
        img = img.permute(2, 0, 1)  # HWC to CHW
        
        return img, labels
    
    def _resize_and_pad(self, img):
        """Resize and pad image to square while maintaining aspect ratio"""
        width, height = img.size
        
        # Calculate new dimensions
        if height > width:
            new_height = self.img_size
            new_width = int(width * (self.img_size / height))
        else:
            new_width = self.img_size
            new_height = int(height * (self.img_size / width))
            
        # Resize
        img = img.resize((new_width, new_height), Image.BILINEAR)
        
        # Create new square image
        new_img = Image.new('RGB', (self.img_size, self.img_size), (114, 114, 114))
        
        # Paste resized image in center
        paste_x = (self.img_size - new_width) // 2
        paste_y = (self.img_size - new_height) // 2
        new_img.paste(img, (paste_x, paste_y))
        
        return new_img
    
    def collate_fn(self, batch):
        """Custom collate function for DataLoader"""
        imgs, labels = zip(*batch)
        
        # Stack images
        imgs = torch.stack(imgs)
        
        # Process labels
        max_num_labels = max(label.shape[0] for label in labels)
        batch_labels = torch.zeros((len(labels), max_num_labels, 5))
        
        for i, label in enumerate(labels):
            if label.shape[0] > 0:
                batch_labels[i, :label.shape[0]] = label
        
        return imgs, batch_labels