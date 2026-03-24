"""
Traffic Sign Classification - Main Entry Point
=================================================

This script orchestrates the complete traffic sign classification pipeline:
1. Load training and test data from CSV files
2. Preprocess images
3. Build and train CNN model
4. Train LeNet-5 model
5. Train SVM model
6. Evaluate all models on test data
7. Make predictions
8. Compare models
9. Analysis with F1-Score and Confusion Matrix

Usage:
    python main.py

Requirements:
    - Install dependencies: pip install -r requirements.txt
    - Download and extract dataset to have Train/, Test/, Meta/ folders
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Import our modules
from src import data_loader
from src import preprocess
from src import model as model_module
from src import train as train_module


# ============================================================
# LOGGING SETUP - Logs to both terminal and file
# ============================================================
def setup_logging():
    """
    Setup logging to show on terminal and save to log file
    """
    # Create logs directory if it doesn't exist
    if not os.path.exists('logs'):
        os.makedirs('logs')
    
    # Generate log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'logs/training_{timestamp}.log'
    
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Formatter
    formatter = logging.Formatter('%(message)s')
    
    # File handler (saves to log file)
    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Stream handler (shows on terminal)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    
    # Add both handlers
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    
    return log_filename


def log_info(message):
    """Log message to both terminal and file"""
    logging.info(message)


def log_error(message):
    """Log error to both terminal and file"""
    logging.error(message)


# ============================================================
# CUSTOM PRINT FUNCTION
# ============================================================
class LogWriter:
    """Class to replace print() with dual output (terminal + log file)"""
    
    def __init__(self, *handlers):
        self.handlers = handlers
    
    def write(self, text):
        if text.strip():  # Don't log empty lines
            for handler in self.handlers:
                handler(text)
    
    def flush(self):
        for handler in self.handlers:
            handler.flush()


# Setup dual output
original_stdout = sys.stdout
log_filename = setup_logging()


def plot_confusion_matrix(y_true, y_pred, class_names, title='Confusion Matrix'):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(20, 16))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_").lower()}.png')
    plt.close()
    log_info(f"Confusion matrix saved as {title.replace(' ', '_').lower()}.png")


def evaluate_model_detailed(model, X_test, y_test, model_name, class_names, use_svm=False, svm_dict=None):
    """
    Evaluate model with detailed metrics
    
    Args:
        model: Keras model or None for SVM
        X_test: Test images
        y_test: True labels
        model_name: Name of the model
        class_names: List of class names
        use_svm: Whether to use SVM for prediction
        svm_dict: SVM model dictionary
        
    Returns:
        Dictionary with metrics
    """
    log_info(f"\n{'='*50}")
    log_info(f"Evaluating {model_name}")
    log_info('='*50)
    
    if use_svm and svm_dict is not None:
        # Get predictions from SVM
        y_pred = model_module.predict_svm(svm_dict, X_test)
        accuracy = np.mean(y_pred == y_test)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        log_info(f"{model_name} Accuracy: {accuracy:.4f}")
        log_info(f"{model_name} F1-Score (weighted): {f1:.4f}")
        
        # Plot confusion matrix
        plot_confusion_matrix(y_test, y_pred, class_names, 
                            title=f'{model_name.replace(" ", "_")}_Confusion_Matrix')
        
        return {'accuracy': accuracy, 'f1_score': f1, 'predictions': y_pred}
    else:
        # Get predictions from Keras model
        predictions = train_module.predict(model, X_test, verbose=0)
        y_pred = train_module.get_predictions_classes(predictions)
        
        # Convert y_test from one-hot if needed
        if len(y_test.shape) > 1:
            y_true = np.argmax(y_test, axis=1)
        else:
            y_true = y_test
        
        accuracy = np.mean(y_pred == y_true)
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        log_info(f"{model_name} Accuracy: {accuracy:.4f}")
        log_info(f"{model_name} F1-Score (weighted): {f1:.4f}")
        
        # Plot confusion matrix
        plot_confusion_matrix(y_true, y_pred, class_names,
                            title=f'{model_name.replace(" ", "_")}_Confusion_Matrix')
        
        return {'accuracy': accuracy, 'f1_score': f1, 'predictions': y_pred}


def main():
    """
    Main function that runs the complete pipeline
    """
    log_info("=" * 60)
    log_info("Traffic Sign Classification Pipeline")
    log_info("=" * 60)
    log_info(f"Log file saved to: {log_filename}")
    
    # ============================================================
    # Step 1: Load Data
    # ============================================================
    log_info("\n[Step 1] Loading data...")
    
    # Load training data
    train_images, train_labels = data_loader.load_train_data("Train.csv")
    
    # Load test data
    test_images, test_labels = data_loader.load_test_data("Test.csv")
    
    log_info(f"\nTraining data shape: {train_images.shape}")
    log_info(f"Training labels shape: {train_labels.shape}")
    log_info(f"Test data shape: {test_images.shape}")
    log_info(f"Number of classes: {len(np.unique(train_labels))}")
    
    # Get class names
    class_names = data_loader.get_class_names()
    num_classes = len(class_names)
    
    # ============================================================
    # Step 2: Preprocess Data
    # ============================================================
    log_info("\n[Step 2] Preprocessing data...")
    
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
    train_labels_cat = model_module.convert_labels_to_categorical(
        train_labels, 
        num_classes=num_classes
    )
    
    log_info(f"Processed training images shape: {train_images_processed.shape}")
    log_info(f"Processed test images shape: {test_images_processed.shape}")
    log_info(f"Categorical labels shape: {train_labels_cat.shape}")
    
    # ============================================================
    # Step 3: Split Data for Training/Validation
    # ============================================================
    log_info("\n[Step 3] Splitting data...")
    
    # Split training data into train and validation sets
    X_train, X_val, y_train, y_val = train_module.split_data(
        train_images_processed,
        train_labels_cat,
        test_size=0.2,
        random_state=42
    )
    
    # ============================================================
    # Step 4: Build and Train Main CNN Model
    # ============================================================
    log_info("\n[Step 4] Building and training Main CNN model...")
    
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
    
    # Save CNN model
    model_module.save_model(cnn_model, 'traffic_sign_model.h5')
    
    # ============================================================
    # Step 5: Build and Train LeNet-5 Model
    # ============================================================
    log_info("\n[Step 5] Building and training LeNet-5 model...")
    
    # Build LeNet-5
    lenet5_model = model_module.get_lenet5(
        input_shape=input_shape,
        num_classes=num_classes
    )
    
    # Train LeNet-5
    history_lenet5 = train_module.train_model(
        lenet5_model,
        X_train, y_train,
        X_val, y_val,
        epochs=10,
        batch_size=32,
        verbose=1
    )
    
    # Save LeNet-5 model
    model_module.save_model(lenet5_model, 'lenet5_model.h5')
    
    # ============================================================
    # Step 6: Build and Train SVM Model
    # ============================================================
    log_info("\n[Step 6] Building and training SVM model...")
    
    # Use a subset for SVM training (SVM is slow on large datasets)
    # Use 10000 samples for faster training
    sample_size = min(10000, len(train_images_processed))
    indices = np.random.choice(len(train_images_processed), sample_size, replace=False)
    X_train_svm = train_images_processed[indices]
    y_train_svm = train_labels[indices]  # Use original labels for SVM
    
    # Build SVM
    svm_dict = model_module.build_svm_model(num_classes=num_classes)
    
    # Train SVM
    svm_dict = model_module.train_svm(svm_dict, X_train_svm, y_train_svm)
    
    # ============================================================
    # Step 7: Evaluate All Models
    # ============================================================
    log_info("\n[Step 7] Evaluating all models on test data...")
    
    # Prepare test labels
    if test_labels is not None:
        test_labels_cat = model_module.convert_labels_to_categorical(
            test_labels, 
            num_classes=num_classes
        )
    
    # Evaluate CNN
    cnn_results = evaluate_model_detailed(
        cnn_model, test_images_processed, test_labels,
        "CNN", class_names
    )
    
    # Evaluate LeNet-5
    lenet5_results = evaluate_model_detailed(
        lenet5_model, test_images_processed, test_labels,
        "LeNet-5", class_names
    )
    
    # Evaluate SVM
    svm_results = evaluate_model_detailed(
        None, test_images_processed, test_labels,
        "SVM", class_names, use_svm=True, svm_dict=svm_dict
    )
    
    # ============================================================
    # Step 8: Compare Models
    # ============================================================
    log_info("\n[Step 8] Comparing models...")
    
    log_info("\n" + "="*60)
    log_info("MODEL COMPARISON")
    log_info("="*60)
    log_info(f"{'Model':<15} {'Accuracy':<15} {'F1-Score':<15}")
    log_info("-"*60)
    log_info(f"{'CNN':<15} {cnn_results['accuracy']:<15.4f} {cnn_results['f1_score']:<15.4f}")
    log_info(f"{'LeNet-5':<15} {lenet5_results['accuracy']:<15.4f} {lenet5_results['f1_score']:<15.4f}")
    log_info(f"{'SVM':<15} {svm_results['accuracy']:<15.4f} {svm_results['f1_score']:<15.4f}")
    log_info("="*60)
    
    # Determine best model
    best_model = "CNN"
    best_accuracy = cnn_results['accuracy']
    if lenet5_results['accuracy'] > best_accuracy:
        best_model = "LeNet-5"
        best_accuracy = lenet5_results['accuracy']
    if svm_results['accuracy'] > best_accuracy:
        best_model = "SVM"
        best_accuracy = svm_results['accuracy']
    
    log_info(f"\nBest performing model: {best_model} with accuracy: {best_accuracy:.4f}")
    
    # ============================================================
    # Step 9: Analysis (F1-Score & Confusion Matrix)
    # ============================================================
    log_info("\n[Step 9] Analysis...")
    
    # Use the best model for detailed analysis (CNN by default)
    log_info("\nDetailed Analysis for CNN Model:")
    log_info("-" * 40)
    
    # Get predictions from CNN
    predictions = train_module.predict(cnn_model, test_images_processed, verbose=0)
    y_pred = train_module.get_predictions_classes(predictions)
    y_true = test_labels
    
    # Classification report
    log_info("\nClassification Report:")
    log_info(classification_report(y_true, y_pred, target_names=class_names))
    
    # Per-class F1-Score analysis
    f1_per_class = f1_score(y_true, y_pred, average=None)
    
    # Find best and worst performing classes
    best_class_idx = np.argmax(f1_per_class)
    worst_class_idx = np.argmin(f1_per_class)
    
    log_info(f"\nBest performing class: {class_names[best_class_idx]} (F1: {f1_per_class[best_class_idx]:.4f})")
    log_info(f"Worst performing class: {class_names[worst_class_idx]} (F1: {f1_per_class[worst_class_idx]:.4f})")
    
    # Show classes with F1 < 0.5
    low_f1_classes = [(class_names[i], f1_per_class[i]) for i in range(len(f1_per_class)) if f1_per_class[i] < 0.5]
    if low_f1_classes:
        log_info("\nClasses with F1-Score < 0.5:")
        for name, score in low_f1_classes:
            log_info(f"  - {name}: {score:.4f}")
    
    log_info("\n" + "=" * 60)
    log_info("Pipeline completed successfully!")
    log_info(f"Log file saved to: {log_filename}")
    log_info("=" * 60)


if __name__ == "__main__":
    # Run the main pipeline
    try:
        main()
    except Exception as e:
        log_error(f"\nError occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
