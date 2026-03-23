"""
Model Module
Defines the CNN model architecture for traffic sign classification
"""
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical


# Image size for CNN input (from original notebook)
IMG_SIZE = 32


def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=43):
    """
    Build CNN model for traffic sign classification
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of traffic sign classes
        
    Returns:
        Compiled Keras model
    """
    print(f"Building CNN model with input shape: {input_shape}")
    print(f"Number of classes: {num_classes}")
    
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Fully Connected Layers
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    # Print model summary
    model.summary()
    
    return model


def compile_model(model, optimizer='adam', loss='categorical_crossentropy', 
                   metrics=['accuracy']):
    """
    Compile the Keras model
    
    Args:
        model: Keras model to compile
        optimizer: Optimizer to use
        loss: Loss function
        metrics: List of metrics to track
        
    Returns:
        Compiled model
    """
    print(f"Compiling model with optimizer: {optimizer}")
    
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics
    )
    
    return model


def get_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=43):
    """
    Build and compile the model
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of classes
        
    Returns:
        Compiled Keras model
    """
    model = build_model(input_shape, num_classes)
    model = compile_model(model)
    return model


def save_model(model, path='traffic_sign_model.h5'):
    """
    Save model to file
    
    Args:
        model: Keras model
        path: Path to save model
    """
    print(f"Saving model to {path}")
    model.save(path)
    print("Model saved successfully")


def load_model(path='traffic_sign_model.h5'):
    """
    Load model from file
    
    Args:
        path: Path to model file
        
    Returns:
        Loaded Keras model
    """
    print(f"Loading model from {path}")
    model = tf.keras.models.load_model(path)
    print("Model loaded successfully")
    return model


def convert_labels_to_categorical(labels, num_classes=43):
    """
    Convert integer labels to categorical one-hot encoding
    
    Args:
        labels: Array of integer labels
        num_classes: Number of classes
        
    Returns:
        One-hot encoded labels
    """
    return to_categorical(labels, num_classes=num_classes)


if __name__ == "__main__":
    # Test model building
    print("Testing model module...")
    
    # Build model
    model = get_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=43)
    
    print("\nModel built successfully!")
    print(f"Total parameters: {model.count_params():,}")
