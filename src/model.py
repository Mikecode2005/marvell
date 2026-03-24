"""
Model Module
Defines the CNN model architecture for traffic sign classification
"""
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import numpy as np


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


def build_lenet5(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=43):
    """
    Build LeNet-5 model for traffic sign classification
    Simple CNN with 2 convolutional layers
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of traffic sign classes
        
    Returns:
        Compiled Keras model
    """
    print(f"Building LeNet-5 model with input shape: {input_shape}")
    print(f"Number of classes: {num_classes}")
    
    model = Sequential([
        # First Conv Layer (LeNet-5 style)
        Conv2D(6, (5, 5), activation='tanh', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        
        # Second Conv Layer
        Conv2D(16, (5, 5), activation='tanh'),
        MaxPooling2D((2, 2)),
        
        # Fully Connected Layers
        Flatten(),
        Dense(120, activation='tanh'),
        Dense(84, activation='tanh'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.summary()
    
    return model


def build_svm_model(num_classes=43):
    """
    Build SVM model for traffic sign classification
    Note: SVM doesn't use Keras, it's sklearn-based
    
    Args:
        num_classes: Number of traffic sign classes
        
    Returns:
        Dictionary with 'model' and 'scaler'
    """
    print(f"Building SVM model with {num_classes} classes")
    
    # SVM with RBF kernel - good balance of speed and accuracy
    svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
    
    # Scaler for preprocessing
    scaler = StandardScaler()
    
    return {'model': svm, 'scaler': scaler}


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


def get_lenet5(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=43):
    """
    Build and compile LeNet-5 model
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of classes
        
    Returns:
        Compiled Keras model
    """
    model = build_lenet5(input_shape, num_classes)
    model = compile_model(model, optimizer='adam')
    return model


def train_svm(svm_dict, X_train, y_train):
    """
    Train SVM model
    
    Args:
        svm_dict: Dictionary with 'model' and 'scaler'
        X_train: Training images
        y_train: Training labels
        
    Returns:
        Trained SVM dictionary
    """
    print("Training SVM model...")
    
    # Flatten images for SVM
    X_flat = X_train.reshape(X_train.shape[0], -1)
    
    # Scale the data
    X_scaled = svm_dict['scaler'].fit_transform(X_flat)
    
    # Train SVM
    svm_dict['model'].fit(X_scaled, y_train)
    
    print("SVM training complete!")
    return svm_dict


def predict_svm(svm_dict, X_test):
    """
    Make predictions with SVM model
    
    Args:
        svm_dict: Dictionary with 'model' and 'scaler'
        X_test: Test images
        
    Returns:
        Predictions
    """
    # Flatten images
    X_flat = X_test.reshape(X_test.shape[0], -1)
    
    # Scale the data
    X_scaled = svm_dict['scaler'].transform(X_flat)
    
    # Predict
    predictions = svm_dict['model'].predict(X_scaled)
    
    return predictions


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
    
    # Build main CNN model
    model = get_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=43)
    
    # Build LeNet-5
    lenet5 = get_lenet5(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=43)
    
    # Build SVM
    svm = build_svm_model(num_classes=43)
    
    print("\nAll models built successfully!")
    print(f"CNN parameters: {model.count_params():,}")
    print(f"LeNet-5 parameters: {lenet5.count_params():,}")
