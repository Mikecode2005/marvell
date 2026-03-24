# Traffic Sign Classification - Methodology Report

## 1. Overview

This project implements a traffic sign classification system using Deep Learning and Machine Learning approaches. The system uses three different models to classify German traffic signs into 43 categories.

---

## 2. Data Loading

### 2.1 Data Sources
- **Training Data**: 39,209 images loaded from `Train.csv`
- **Test Data**: 12,630 images loaded from `Test.csv`
- **Image Format**: RGB color images
- **Target Size**: 32x32 pixels

### 2.2 Loading Process
The data loader reads CSV files containing:
- **Path**: Location of the image file
- **ClassId**: The category label (0-42, representing 43 traffic sign classes)

Each image is:
1. Read using OpenCV (`cv2.imread`)
2. Resized to 32x32 pixels
3. Appended to a list with its corresponding label

---

## 3. Data Preprocessing

### 3.1 Image Resizing
- **Original Size**: Variable (different sizes)
- **Target Size**: 32x32 pixels
- **Interpolation**: INTER_LINEAR (bilinear interpolation)

All images are resized to a consistent size to create uniform input arrays for the neural networks.

### 3.2 Normalization
- **Method**: Pixel value scaling to [0, 1] range
- **Formula**: `normalized = image.astype('float32') / 255.0`

This converts pixel values from [0, 255] to [0, 1], which:
- Speeds up training
- Prevents gradient explosion
- Improves model convergence

### 3.3 Label Encoding
- **Method**: One-Hot Encoding (Categorical)
- **Format**: Labels converted to binary vectors of length 43
- **Example**: Class 5 → [0, 0, 0, 0, 0, 1, 0, ..., 0]

---

## 4. Train/Validation Split

### 4.1 Split Ratio
- **Training Set**: 80% (31,367 samples)
- **Validation Set**: 20% (7,842 samples)
- **Random State**: 42 (for reproducibility)

### 4.2 Why Split Data?
- **Training Set**: Used to learn model parameters
- **Validation Set**: Used to tune hyperparameters and prevent overfitting

---

## 5. Model Architectures

### 5.1 Main CNN (Convolutional Neural Network)

| Layer | Type | Output Shape | Parameters |
|-------|------|--------------|------------|
| 1 | Conv2D | (30, 30, 32) | 896 |
| 2 | MaxPooling2D | (15, 15, 32) | 0 |
| 3 | Dropout | (15, 15, 32) | 0 |
| 4 | Conv2D | (13, 13, 64) | 18,496 |
| 5 | MaxPooling2D | (6, 6, 64) | 0 |
| 6 | Dropout | (6, 6, 64) | 0 |
| 7 | Conv2D | (4, 4, 128) | 73,856 |
| 8 | MaxPooling2D | (2, 2, 128) | 0 |
| 9 | Dropout | (2, 2, 128) | 0 |
| 10 | Flatten | 512 | 0 |
| 11 | Dense | 256 | 131,328 |
| 12 | Dropout | 256 | 0 |
| 13 | Dense | 43 | 11,051 |

**Total Parameters**: 235,627

#### Layer Explanations:
- **Conv2D**: Extracts features using learnable filters
- **MaxPooling2D**: Reduces spatial dimensions, retains important features
- **Dropout**: Prevents overfitting by randomly disabling neurons
- **Flatten**: Converts 2D feature maps to 1D vector
- **Dense**: Fully connected layer for classification

### 5.2 LeNet-5 Model

| Layer | Type | Output Shape | Parameters |
|-------|------|--------------|------------|
| 1 | Conv2D (6 filters, 5x5) | (28, 28, 6) | 456 |
| 2 | MaxPooling2D | (14, 14, 6) | 0 |
| 3 | Conv2D (16 filters, 5x5) | (10, 10, 16) | 2,416 |
| 4 | MaxPooling2D | (5, 5, 16) | 0 |
| 5 | Flatten | 400 | 0 |
| 6 | Dense | 120 | 48,120 |
| 7 | Dense | 84 | 10,164 |
| 8 | Dense | 43 | 3,655 |

**Total Parameters**: 64,811

**Difference from CNN**:
- Fewer layers and parameters
- Uses tanh activation instead of relu
- Faster training, slightly lower accuracy

### 5.3 SVM (Support Vector Machine)

| Component | Description |
|-----------|-------------|
| Kernel | RBF (Radial Basis Function) |
| C (Regularization) | 10 |
| Gamma | 'scale' (automatic) |
| Preprocessing | StandardScaler normalization |

**How SVM Works**:
1. Flattens images to 1D vectors (32×32×3 = 3,072 features)
2. Scales features using StandardScaler
3. Finds optimal hyperplane to separate 43 classes
4. Uses support vectors for classification

---

## 6. Training Parameters

### 6.1 Epochs
- **Value**: 10
- **Definition**: One epoch = one complete pass through the entire training dataset
- **Why 10?**: Good balance between training time and model performance

### 6.2 Batch Size
- **Value**: 32
- **Definition**: Number of samples processed before updating model weights
- **Why 32?**: 
  - Small enough for GPU memory efficiency
  - Large enough for stable gradient estimates
  - Standard practice in deep learning

### 6.3 Optimizer
- **Algorithm**: Adam (Adaptive Moment Estimation)
- **Learning Rate**: Default (0.001)
- **Advantages**:
  - Adaptive learning rates for each parameter
  - Combines momentum and RMSprop benefits
  - Fast convergence

### 6.4 Loss Function
- **Type**: Categorical Cross-Entropy
- **Formula**: `-Σ y_true * log(y_pred)`
- **Use Case**: Multi-class classification problems
- **Why?**: Measures difference between predicted and actual probability distributions

---

## 7. Evaluation Metrics

### 7.1 Accuracy
- **Definition**: Percentage of correct predictions
- **Formula**: `(True Positives + True Negatives) / Total Samples`
- **Our Results**:
  - CNN: 95.57%
  - LeNet-5: 93.15%
  - SVM: (in progress)

### 7.2 F1-Score
- **Definition**: Harmonic mean of Precision and Recall
- **Formula**: `2 × (Precision × Recall) / (Precision + Recall)`
- **Range**: 0 to 1 (higher is better)
- **Why use F1?**: Balances precision and recall, especially important for imbalanced classes

### 7.3 Confusion Matrix
- **Definition**: Table showing correct vs. incorrect predictions
- **Rows**: Actual classes
- **Columns**: Predicted classes
- **Use**: Identifies which classes are commonly confused

---

## 8. Key Concepts Explained

### 8.1 Convolutional Neural Network (CNN)
A CNN uses convolutional layers to automatically learn spatial hierarchies of features:
- **First layers**: Detect edges, colors, textures
- **Middle layers**: Detect shapes, patterns
- **Deeper layers**: Detect complex objects (traffic signs)

### 8.2 Dropout
A regularization technique that randomly "drops out" (sets to zero) neurons during training:
- **Purpose**: Prevents overfitting
- **Rate**: 0.25 (25% of neurons disabled)

### 8.3 Activation Functions
- **ReLU (Rectified Linear Unit)**: `f(x) = max(0, x)` - Most common in deep learning
- **Softmax**: `e^x / Σe^x` - Used in output layer for multi-class classification
- **Tanh**: `e^x - e^-x / e^x + e^-x` - Used in LeNet-5

### 8.4 Overfitting vs. Underfitting
- **Overfitting**: Model memorizes training data (high train accuracy, low test accuracy)
- **Underfitting**: Model fails to learn patterns (low accuracy on both sets)
- **Solution**: Use validation data, dropout, early stopping

---

## 9. Results Summary

| Model | Parameters | Training Accuracy | Validation Accuracy |
|-------|------------|------------------|---------------------|
| CNN | 235,627 | 96.39% | 99.25% |
| LeNet-5 | 64,811 | 99.88% | 99.02% |
| SVM | N/A | N/A | N/A |

---

## 10. Conclusion

This project demonstrates:
1. **Deep Learning** with CNNs achieves high accuracy (>95%) on traffic sign classification
2. **LeNet-5** provides a lighter, faster alternative with slightly lower accuracy
3. **SVM** serves as a classical ML baseline for comparison
4. **Proper preprocessing** (normalization, resizing) is crucial for success
5. **Evaluation metrics** like F1-Score provide deeper insight than accuracy alone

---

This project focuses on building an intelligent traffic sign classification system using both deep learning and traditional machine learning techniques. The goal is simple in idea but powerful in application: automatically recognize and classify German traffic signs into 43 distinct categories using image data.

To achieve this, three different models were explored—a custom Convolutional Neural Network (CNN), the classic LeNet-5 architecture, and a Support Vector Machine (SVM). Each model represents a different philosophy of machine learning, allowing for both performance comparison and deeper understanding.

Data Collection and Loading

The system is built on a well-structured dataset consisting of over 50,000 images. Specifically, 39,209 images are used for training, while 12,630 are reserved for testing. Each image is labeled with a class ID ranging from 0 to 42, representing the 43 different traffic sign categories.

Rather than loading images directly in bulk, the system uses CSV files (Train.csv and Test.csv) that contain two key pieces of information: the file path to each image and its corresponding label. Using OpenCV in Python, each image is read from disk and resized to a uniform size of 32×32 pixels. This resizing step is critical because neural networks require consistent input dimensions.

Data Preprocessing

Before feeding the images into any model, several preprocessing steps are applied to ensure the data is clean, consistent, and suitable for learning.

First, all images are resized to 32×32 pixels. This reduces computational cost while preserving enough visual detail for classification. Bilinear interpolation is used during resizing to maintain image quality.

Next comes normalization. Pixel values originally range from 0 to 255, but neural networks perform better when inputs are scaled. By dividing every pixel value by 255, the data is transformed into a range between 0 and 1. This simple step significantly improves training stability and speed.

The labels also need to be transformed. Instead of using raw class numbers, the system converts them into one-hot encoded vectors. This means each label becomes a binary vector of length 43, where only one position is “1” and the rest are “0.” This format is ideal for multi-class classification problems.

Training and Validation Split

To properly evaluate model performance, the dataset is split into two parts: training and validation. Eighty percent of the data is used for training, while the remaining twenty percent is used for validation.

The training set allows the model to learn patterns, while the validation set helps monitor how well the model generalizes to unseen data. This separation is essential for detecting overfitting—when a model performs well on training data but poorly on new data.

Model Architectures
1. Convolutional Neural Network (CNN)

The primary model in this project is a deep CNN designed to automatically extract features from images.

It consists of multiple convolutional layers that detect patterns such as edges, textures, and shapes. These are followed by max-pooling layers that reduce the spatial size of the data while keeping important features. Dropout layers are also included to randomly disable neurons during training, which helps prevent overfitting.

As the network progresses, the extracted features are flattened into a one-dimensional vector and passed through fully connected (dense) layers. The final output layer uses a softmax activation function to produce probabilities for each of the 43 classes.

With over 235,000 parameters, this model is powerful and capable of capturing complex visual patterns in traffic signs.

2. LeNet-5

LeNet-5 is a classic CNN architecture that is much simpler than the custom CNN used here. Originally designed for handwritten digit recognition, it has fewer layers and significantly fewer parameters—around 64,000.

Unlike the modern CNN, LeNet-5 uses the tanh activation function instead of ReLU. It also has a more straightforward structure, making it faster to train but slightly less flexible in capturing complex patterns.

Despite its simplicity, it still performs impressively well, showing that even older architectures remain relevant when applied correctly.

3. Support Vector Machine (SVM)

To provide a baseline comparison, a Support Vector Machine is also used. Unlike CNNs, which learn features automatically, SVM requires the images to be flattened into one-dimensional vectors.

Each image becomes a vector of 3,072 features (32 × 32 × 3). These features are then scaled using standard normalization techniques before training.

The SVM uses a Radial Basis Function (RBF) kernel to separate data into different classes by finding optimal boundaries in high-dimensional space. While powerful for smaller or simpler datasets, SVMs generally struggle with large image datasets compared to deep learning models.

Training Configuration

Training is performed over 10 epochs, meaning the model sees the entire training dataset ten times. This provides a balance between learning enough patterns and avoiding excessive computation.

A batch size of 32 is used, which means the model processes 32 images at a time before updating its weights. This is a common choice that balances memory efficiency and stable learning.

The optimizer used is Adam, one of the most effective optimization algorithms in deep learning. It adapts the learning rate automatically for each parameter, leading to faster and more stable convergence.

For the loss function, categorical cross-entropy is used. This function measures how far the predicted probability distribution is from the actual distribution and is ideal for multi-class classification tasks.

Evaluation Metrics

To assess performance, several evaluation metrics are used.

Accuracy measures the percentage of correct predictions and provides a general sense of performance. However, it does not always tell the full story, especially when dealing with imbalanced data.

The F1-score is also considered, as it balances precision and recall. This makes it more reliable for evaluating classification performance across all classes.

Additionally, confusion matrices are used to analyze how the model performs on each class. They reveal which traffic signs are commonly misclassified, providing insights for improvement.

Key Concepts Behind the System

At the core of this project is the idea that CNNs learn hierarchical features. Early layers detect simple patterns like edges, while deeper layers recognize complex shapes such as specific traffic signs.

Dropout plays a critical role in ensuring the model does not simply memorize the training data. By randomly disabling neurons during training, it forces the network to learn more robust features.

Activation functions also shape how the model learns. ReLU introduces non-linearity and speeds up training, while softmax converts outputs into probabilities that sum to one.

Results and Performance

The results show that deep learning models outperform traditional methods for this task.

The custom CNN achieves over 95% accuracy, demonstrating strong performance in recognizing traffic signs. LeNet-5, despite being simpler, achieves slightly lower but still impressive accuracy. The SVM model serves as a useful comparison point, though its performance is typically lower due to its inability to capture spatial features effectively.
