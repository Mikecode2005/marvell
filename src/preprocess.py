"""
Preprocessing Module
Handles image preprocessing for the traffic sign classifier
"""
import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler


# Image size for CNN input (from original notebook)
IMG_SIZE = 32


def resize_image(image, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Resize image to target size
    
    Args:
        image: Input image (numpy array)
        target_size: Tuple of (width, height)
        
    Returns:
        Resized image
    """
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)


def resize_images(images, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Resize multiple images
    
    Args:
        images: Array of images
        target_size: Tuple of (width, height)
        
    Returns:
        Array of resized images
    """
    resized = []
    for img in images:
        resized.append(cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR))
    return np.array(resized)


def normalize_images(images):
    """
    Normalize image pixel values to [0, 1] range
    
    Args:
        images: Array of images with pixel values in [0, 255]
        
    Returns:
        Normalized images with values in [0, 1]
    """
    return images.astype('float32') / 255.0


def grayscale_images(images):
    """
    Convert images to grayscale
    
    Args:
        images: Array of color images
        
    Returns:
        Array of grayscale images
    """
    gray = []
    for img in images:
        # Convert to grayscale using OpenCV
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray.append(gray_img)
    return np.array(gray)


def apply_clahe(images):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) 
    to improve image contrast
    
    Args:
        images: Array of grayscale images
        
    Returns:
        Array of enhanced images
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = []
    for img in images:
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        enhanced.append(clahe.apply(img))
    return np.array(enhanced)


def preprocess_images(images, target_size=(IMG_SIZE, IMG_SIZE), 
                       normalize=True, use_grayscale=False, use_clahe=False):
    """
    Full preprocessing pipeline for images
    
    Args:
        images: Array of input images
        target_size: Target image size (width, height)
        normalize: Whether to normalize pixel values to [0, 1]
        use_grayscale: Whether to convert to grayscale
        use_clahe: Whether to apply CLAHE enhancement
        
    Returns:
        Preprocessed images
    """
    print(f"Preprocessing {len(images)} images...")
    
    # Step 1: Resize images
    resized = resize_images(images, target_size)
    print(f"  - Resized to {target_size}")
    
    # Step 2: Optional grayscale conversion
    if use_grayscale:
        resized = grayscale_images(resized)
        # Add channel dimension for CNN
        resized = np.expand_dims(resized, axis=-1)
        print(f"  - Converted to grayscale")
    else:
        # Keep color images (add channel dimension if needed)
        if len(resized.shape) == 3:
            resized = np.expand_dims(resized, axis=-1)
    
    # Step 3: Optional CLAHE
    if use_clahe:
        # Reshape for CLAHE processing
        if use_grayscale:
            temp = np.squeeze(resized, axis=-1)
        else:
            temp = np.squeeze(resized, axis=-1)
            # Convert to grayscale for CLAHE
            temp = grayscale_images(images)
        
        enhanced = apply_clahe(temp)
        if use_grayscale:
            resized = np.expand_dims(enhanced, axis=-1)
        print(f"  - Applied CLAHE")
    
    # Step 4: Normalize
    if normalize:
        resized = normalize_images(resized)
        print(f"  - Normalized pixel values")
    
    print(f"Preprocessing complete. Shape: {resized.shape}")
    
    return resized


def preprocess_single_image(image, target_size=(IMG_SIZE, IMG_SIZE), 
                             normalize=True):
    """
    Preprocess a single image
    
    Args:
        image: Input image
        target_size: Target image size
        normalize: Whether to normalize
        
    Returns:
        Preprocessed image
    """
    # Resize
    resized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    
    # Add channel dimension if needed
    if len(resized.shape) == 2:
        resized = np.expand_dims(resized, axis=-1)
    elif len(resized.shape) == 3 and resized.shape[-1] != 1:
        resized = np.expand_dims(resized, axis=0)
    else:
        resized = np.expand_dims(resized, axis=0)
    
    # Normalize
    if normalize:
        resized = resized.astype('float32') / 255.0
    
    return resized


def crop_roi(image, roi):
    """
    Crop image to ROI (Region of Interest)
    
    Args:
        image: Input image
        roi: Tuple of (x1, y1, x2, y2)
        
    Returns:
        Cropped image
    """
    x1, y1, x2, y2 = roi
    return image[y1:y2, x1:x2]


def preprocess_with_roi(images, rois, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Preprocess images with ROI cropping
    
    Args:
        images: Array of images
        rois: Array of ROI coordinates (x1, y1, x2, y2)
        target_size: Target image size
        
    Returns:
        Preprocessed images
    """
    cropped = []
    for img, roi in zip(images, rois):
        if roi is not None and not any(x is None for x in roi):
            cropped_img = crop_roi(img, roi)
        else:
            cropped_img = img
        cropped.append(cv2.resize(cropped_img, target_size))
    
    cropped = np.array(cropped)
    return normalize_images(cropped)


if __name__ == "__main__":
    # Test preprocessing
    print("Testing preprocessing module...")
    
    # Create dummy images
    test_images = np.random.randint(0, 255, (10, 64, 64, 3), dtype=np.uint8)
    
    # Preprocess
    processed = preprocess_images(test_images, normalize=True)
    print(f"Test images shape: {test_images.shape}")
    print(f"Processed images shape: {processed.shape}")
    print(f"Pixel value range: [{processed.min():.2f}, {processed.max():.2f}]")
