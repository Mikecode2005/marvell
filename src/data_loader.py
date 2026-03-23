"""
Data Loader Module
Loads training and test data from CSV files and images
"""
import os
import cv2
import numpy as np
import pandas as pd

# Consistent image size for all loaded images
IMG_SIZE = 32


def load_train_data(csv_path="Train.csv"):
    """
    Load training data from CSV file
    
    Args:
        csv_path: Path to Train.csv file
        
    Returns:
        images: numpy array of images
        labels: numpy array of class labels
    """
    print(f"Loading training data from {csv_path}...")
    
    # Read CSV file
    train_df = pd.read_csv(csv_path)
    print(f"Found {len(train_df)} training samples")
    
    images = []
    labels = []
    
    # Load each image
    for idx, row in train_df.iterrows():
        img_path = row['Path']
        
        # Check if image file exists
        if os.path.exists(img_path):
            # Read image using OpenCV
            img = cv2.imread(img_path)
            if img is not None:
                # Resize to consistent size to avoid inhomogeneous array error
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(row['ClassId'])
            else:
                print(f"Warning: Could not read image {img_path}")
        else:
            print(f"Warning: Image not found: {img_path}")
        
        # Print progress every 1000 samples
        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1}/{len(train_df)} images...")
    
    print(f"Successfully loaded {len(images)} training images")
    
    return np.array(images), np.array(labels)


def load_test_data(csv_path="Test.csv"):
    """
    Load test data from CSV file
    
    Args:
        csv_path: Path to Test.csv file
        
    Returns:
        images: numpy array of images
        labels: numpy array of class labels (if available)
    """
    print(f"Loading test data from {csv_path}...")
    
    # Read CSV file
    test_df = pd.read_csv(csv_path)
    print(f"Found {len(test_df)} test samples")
    
    images = []
    labels = []
    
    # Load each image
    for idx, row in test_df.iterrows():
        img_path = row['Path']
        
        # Check if image file exists
        if os.path.exists(img_path):
            # Read image using OpenCV
            img = cv2.imread(img_path)
            if img is not None:
                # Resize to consistent size to avoid inhomogeneous array error
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                # ClassId might not be in test data
                if 'ClassId' in row:
                    labels.append(row['ClassId'])
            else:
                print(f"Warning: Could not read image {img_path}")
        else:
            print(f"Warning: Image not found: {img_path}")
        
        # Print progress every 1000 samples
        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1}/{len(test_df)} images...")
    
    print(f"Successfully loaded {len(images)} test images")
    
    if labels:
        return np.array(images), np.array(labels)
    else:
        return np.array(images), None


def load_meta_data(csv_path="Meta.csv"):
    """
    Load meta data (class samples) from CSV file
    
    Args:
        csv_path: Path to Meta.csv file
        
    Returns:
        images: numpy array of images
        class_ids: numpy array of class IDs
    """
    print(f"Loading meta data from {csv_path}...")
    
    # Read CSV file
    meta_df = pd.read_csv(csv_path)
    print(f"Found {len(meta_df)} meta samples")
    
    images = []
    class_ids = []
    
    # Load each image
    for idx, row in meta_df.iterrows():
        img_path = row['Path']
        
        # Check if image file exists
        if os.path.exists(img_path):
            # Read image using OpenCV
            img = cv2.imread(img_path)
            if img is not None:
                # Resize to consistent size to avoid inhomogeneous array error
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                class_ids.append(row['ClassId'])
            else:
                print(f"Warning: Could not read image {img_path}")
        else:
            print(f"Warning: Image not found: {img_path}")
    
    print(f"Successfully loaded {len(images)} meta images")
    
    return np.array(images), np.array(class_ids)


def get_class_names():
    """
    Get traffic sign class names
    
    Returns:
        List of class names (43 classes for German Traffic Sign Recognition)
    """
    return [
        'Speed limit 20', 'Speed limit 30', 'Speed limit 50', 'Speed limit 60',
        'Speed limit 70', 'Speed limit 80', 'End of speed limit 80', 'Speed limit 100',
        'Speed limit 120', 'No passing', 'No passing for vehicles over 3.5 tons',
        'Right-of-way at next intersection', 'Priority road', 'Yield', 'Stop',
        'No vehicles', 'Vehicles over 3.5 tons prohibited', 'No entry', 'General caution',
        'Dangerous curve left', 'Dangerous curve right', 'Double curve', 'Bumpy road',
        'Slippery road', 'Road narrows on right', 'Road work', 'Traffic signals',
        'Pedestrians', 'Children crossing', 'Bicycles crossing', 'Beware of ice',
        'Wild animals', 'End of all restrictions', 'Turn right ahead', 'Turn left ahead',
        'Ahead only', 'Go straight or right', 'Go straight or left', 'Keep right',
        'Keep left', 'Roundabout mandatory', 'End of no passing',
        'End of no passing for vehicles over 3.5 tons'
    ]


if __name__ == "__main__":
    # Test loading data
    print("Testing data loader...")
    
    # Try to load training data
    try:
        images, labels = load_train_data("Train.csv")
        print(f"Training data shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Number of classes: {len(np.unique(labels))}")
    except Exception as e:
        print(f"Error loading training data: {e}")
    
    # Try to load test data
    try:
        test_images, test_labels = load_test_data("Test.csv")
        print(f"Test data shape: {test_images.shape}")
    except Exception as e:
        print(f"Error loading test data: {e}")
