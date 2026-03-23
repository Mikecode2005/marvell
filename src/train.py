"""
Training Module
Handles model training and evaluation
"""
import numpy as np
from sklearn.model_selection import train_test_split


def split_data(images, labels, test_size=0.2, random_state=42):
    """
    Split data into training and validation sets
    
    Args:
        images: Array of images
        labels: Array of labels
        test_size: Fraction of data for validation
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_val, y_train, y_val
    """
    print(f"Splitting data with test_size={test_size}")
    
    X_train, X_val, y_train, y_val = train_test_split(
        images, labels, 
        test_size=test_size, 
        random_state=random_state,
        stratify=labels
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    return X_train, X_val, y_train, y_val


def train_model(model, X_train, y_train, X_val, y_val, 
                epochs=10, batch_size=32, verbose=1):
    """
    Train the model
    
    Args:
        model: Keras model
        X_train: Training images
        y_train: Training labels
        X_val: Validation images
        y_val: Validation labels
        epochs: Number of training epochs
        batch_size: Batch size
        verbose: Verbosity level
        
    Returns:
        Training history
    """
    print(f"Training model for {epochs} epochs...")
    print(f"Batch size: {batch_size}")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose
    )
    
    return history


def evaluate_model(model, X_test, y_test, verbose=1):
    """
    Evaluate model on test data
    
    Args:
        model: Trained Keras model
        X_test: Test images
        y_test: Test labels
        verbose: Verbosity level
        
    Returns:
        Evaluation metrics
    """
    print("Evaluating model on test data...")
    
    results = model.evaluate(X_test, y_test, verbose=verbose)
    
    print(f"\nTest Results:")
    print(f"  Loss: {results[0]:.4f}")
    print(f"  Accuracy: {results[1]:.4f}")
    
    return results


def predict(model, X, verbose=1):
    """
    Make predictions on data
    
    Args:
        model: Trained Keras model
        X: Input images
        verbose: Verbosity level
        
    Returns:
        Predictions
    """
    predictions = model.predict(X, verbose=verbose)
    return predictions


def get_predictions_classes(predictions):
    """
    Convert prediction probabilities to class labels
    
    Args:
        predictions: Array of prediction probabilities
        
    Returns:
        Array of predicted class indices
    """
    return np.argmax(predictions, axis=1)


def print_training_history(history):
    """
    Print training history summary
    
    Args:
        history: Training history object
    """
    print("\n=== Training History ===")
    
    # Print final metrics
    final_epoch = len(history.history['accuracy']) - 1
    
    print(f"\nFinal Epoch ({final_epoch + 1}):")
    print(f"  Training Accuracy: {history.history['accuracy'][final_epoch]:.4f}")
    print(f"  Training Loss: {history.history['loss'][final_epoch]:.4f}")
    
    if 'val_accuracy' in history.history:
        print(f"  Validation Accuracy: {history.history['val_accuracy'][final_epoch]:.4f}")
        print(f"  Validation Loss: {history.history['val_loss'][final_epoch]:.4f}")


def save_training_history(history, path='training_history.npy'):
    """
    Save training history to file
    
    Args:
        history: Training history object
        path: Path to save history
    """
    print(f"Saving training history to {path}")
    np.save(path, history.history)
    print("History saved successfully")


def load_training_history(path='training_history.npy'):
    """
    Load training history from file
    
    Args:
        path: Path to history file
        
    Returns:
        Training history dictionary
    """
    print(f"Loading training history from {path}")
    history = np.load(path, allow_pickle=True).item()
    print("History loaded successfully")
    return history


if __name__ == "__main__":
    # Test training functions
    print("Testing training module...")
    
    # Create dummy data
    dummy_images = np.random.rand(100, 32, 32, 3)
    dummy_labels = np.random.randint(0, 43, 100)
    
    # Test split
    X_train, X_val, y_train, y_val = split_data(dummy_images, dummy_labels)
    
    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_val shape: {y_val.shape}")
    
    print("\nTraining module tests passed!")
