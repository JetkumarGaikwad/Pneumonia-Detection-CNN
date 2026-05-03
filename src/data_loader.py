import os
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class ChestXrayDataset(Dataset):
    def __init__(self, data_dir, csv_file, transform=None, is_train=True):
        """
        Args:
            data_dir (string): Directory with all the images.
            csv_file (string): Path to the csv file with annotations.
            transform (callable, optional): Optional transform to be applied on a sample.
            is_train (bool): True if training set, False for validation/test.
        """
        self.data_dir = data_dir
        self.csv_file = csv_file
        self.transform = transform
        self.is_train = is_train
        
        # Load the CSV file
        self.df = pd.read_csv(csv_file)
        
        # In ChestX-ray14, the labels are in 'Finding Labels' column, separated by '|'.
        # We want to detect 'Pneumonia'.
        if 'Finding Labels' in self.df.columns:
            self.df['label'] = self.df['Finding Labels'].apply(lambda x: 1 if 'Pneumonia' in x else 0)
        else:
            # Fallback if a different CSV structure is provided
            self.df['label'] = self.df['label'].astype(int)
            
        self.image_names = self.df['Image Index'].values if 'Image Index' in self.df.columns else self.df['image_name'].values
        self.labels = self.df['label'].values
        
    def __len__(self):
        return len(self.df)
    
    def apply_clahe(self, image):
        # Convert PIL image to numpy array (grayscale)
        img_np = np.array(image)
        if len(img_np.shape) == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe = clahe.apply(img_np)
        
        # Convert back to 3 channel as standard models expect 3 channels
        img_clahe = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(img_clahe)

    def __getitem__(self, idx):
        img_name = os.path.join(self.data_dir, self.image_names[idx])
        
        # If image not found, try images/ subdirectory
        if not os.path.exists(img_name):
            img_name = os.path.join(self.data_dir, 'images', self.image_names[idx])
            
        try:
            image = Image.open(img_name).convert('RGB')
        except FileNotFoundError:
            # Provide a dummy image if file is missing to avoid crashing
            # This is helpful for testing pipelines before full download
            image = Image.new('RGB', (256, 256))
            
        # Resize image to 256x256 before CLAHE to drastically save memory and speed up processing
        image = image.resize((256, 256))
            
        # Apply CLAHE
        image = self.apply_clahe(image)
        
        if self.transform:
            image = self.transform(image)
            
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label

def get_transforms(is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def create_data_loaders(data_dir, csv_file, batch_size=32, test_split=0.15, val_split=0.15):
    """
    Splits the dataset and creates DataLoaders for train, val, and test.
    """
    df = pd.read_csv(csv_file)
    
    # Simple split
    from sklearn.model_selection import train_test_split
    
    train_val_df, test_df = train_test_split(df, test_size=test_split, random_state=42)
    val_size = val_split / (1.0 - test_split)
    train_df, val_df = train_test_split(train_val_df, test_size=val_size, random_state=42)
    
    # Save splits temporarily to use in dataset
    train_csv = os.path.join(data_dir, "train_split.csv")
    val_csv = os.path.join(data_dir, "val_split.csv")
    test_csv = os.path.join(data_dir, "test_split.csv")
    
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    
    train_dataset = ChestXrayDataset(data_dir, train_csv, transform=get_transforms(is_train=True))
    val_dataset = ChestXrayDataset(data_dir, val_csv, transform=get_transforms(is_train=False))
    test_dataset = ChestXrayDataset(data_dir, test_csv, transform=get_transforms(is_train=False))
    
    # Calculate pos_weight for BCE loss
    labels = train_dataset.labels
    num_pos = np.sum(labels)
    num_neg = len(labels) - num_pos
    pos_weight = torch.tensor([num_neg / (num_pos + 1e-5)])
    
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin_memory)
    
    return train_loader, val_loader, test_loader, pos_weight
