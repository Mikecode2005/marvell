"""
Traffic Sign Classification - Main Entry Point
=================================================

This script orchestrates the complete traffic sign classification pipeline:
1. Load training and test data from CSV files
2. Preprocess images
3. Build and train CNN model
4. Evaluate on test data
5. Make predictions

Usage:
    python main.py

Requirements:
    - Install dependencies: pip install -r requirements.txt
    - Download and extract dataset to have Train/, Test/, Meta/ folders
"""

import os
import sys
import numpy as np
import pandas as pd

# Import our modules
from src import data_loader
from src import preprocess
from src import model as model_module
from src import train as train_module


def main():
    """
    Main function that runs the complete pipeline
    """
    print("=" * 60)
    print("Traffic Sign Classification Pipeline")
    print("=" * 60)
    
    # ============================================================
    # Step 1: Load Data
    # ============================================================
    print("\n[Step 1] Loading data...")
    
    # Load training data
    train_images, train_labels = data_loader.load_train_data("Train.csv")
    
    # Load test data
    test_images, test_labels = data_loader.load_test_data("Test.csv")
    
    print(f"\nTraining data shape: {train_images.shape}")
    print(f"Training labels shape: {train_labels.shape}")
    print(f"Test data shape: {test_images.shape}")
    print(f"Number of classes: {len(np.unique(train_labels))}")
    
    # ============================================================
    # Step 2: Preprocess Data
    # ============================================================
    print("\n[Step 2] Preprocessing data...")
    
    # Preprocess training images
    train_images_processed = preprocess.preprocess_images(
        train_images,
        target_size=(preprocess.IMG_SIZE, preprocess.IMG_SIZE),
        normalize=True
    )
    
    # Preprocess test images
    test_images_processed = preprocess.preprocess_images(
        test_images,
        target_size=(preprocess.IMG_SIZE, preprocess.IMG_SIZE),
        normalize=True
    )
    
    # Convert labels to categorical (one-hot encoding)
    num_classes = len(np.unique(train_labels))
    train_labels_cat = model_module.convert_labels_to_categorical(
        train_labels, 
        num_classes=num_classes
    )
    
    print(f"Processed training images shape: {train_images_processed.shape}")
    print(f"Processed test images shape: {test_images_processed.shape}")
    print(f"Categorical labels shape: {train_labels_cat.shape}")
    
    # ============================================================
    # Step 3: Split Data for Training/Validation
    # ============================================================
    print("\n[Step 3] Splitting data...")
    
    # Split training data into train and validation sets
    X_train, X_val, y_train, y_val = train_module.split_data(
        train_images_processed,
        train_labels_cat,
        test_size=0.2,
        random_state=42
    )
    
    # ============================================================
    # Step 4: Build Model
    # ============================================================
    print("\n[Step 4] Building model...")
    
    # Get the input shape
    input_shape = (
        preprocess.IMG_SIZE, 
        preprocess.IMG_SIZE, 
        train_images_processed.shape[-1]  # Number of channels
    )
    
    # Build and compile model
    cnn_model = model_module.get_model(
        input_shape=input_shape,
        num_classes=num_classes
    )
    
    # ============================================================
    # Step 5: Train Model
    # ============================================================
    print("\n[Step 5] Training model...")
    
    # Train the model
    history = train_module.train_model(
        cnn_model,
        X_train, y_train,
        X_val, y_val,
        epochs=10,
        batch_size=32,
        verbose=1
    )
    
    # Print training history
    train_module.print_training_history(history)
    
    # ============================================================
    # Step 6: Evaluate on Test Data
    # ============================================================
    print("\n[Step 6] Evaluating on test data...")
    
    # Preprocess test labels if available
    if test_labels is not None:
        test_labels_cat = model_module.convert_labels_to_categorical(
            test_labels, 
            num_classes=num_classes
        )
        
        # Evaluate
        results = train_module.evaluate_model(
            cnn_model,
            test_images_processed,
            test_labels_cat,
            verbose=1
        )
    
    # ============================================================
    # Step 7: Save Model
    # ============================================================
    print("\n[Step 7] Saving model...")
    
    model_module.save_model(cnn_model, 'traffic_sign_model.h5')
    
    # ============================================================
    # Step 8: Make Predictions (Optional)
    # ============================================================
    print("\n[Step 8] Making predictions on test data...")
    
    # Get predictions
    predictions = train_module.predict(cnn_model, test_images_processed, verbose=0)
    
    # Get predicted classes
    predicted_classes = train_module.get_predictions_classes(predictions)
    
    print(f"Made {len(predicted_classes)} predictions")
    
    # Show some predictions
    if test_labels is not None:
        print("\nSample Predictions:")
        print("-" * 40)
        for i in range(min(10, len(predicted_classes))):
            true_label = test_labels[i]
            pred_label = predicted_classes[i]
            correct = "✓" if true_label == pred_label else "✗"
            print(f"Image {i}: True={true_label}, Predicted={pred_label} {correct}")
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    # Run the main pipeline
    try:
        main()
    except Exception as e:
        print(f"\nError occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
