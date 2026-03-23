# Traffic Sign Classification

A CNN-based traffic sign classification project built from Jupyter notebooks into a production-ready Python application.

## Project Overview

This project classifies traffic signs using a Convolutional Neural Network (CNN). It was originally developed as Jupyter notebooks and has been transformed into a modular Python project.

## Project Structure

```
marvell/
├── README.md                # This file
├── requirements.txt        # Python dependencies
├── main.py                 # Main entry point
├── src/
│   ├── __init__.py         # Package marker
│   ├── data_loader.py      # Load data from CSV files
│   ├── preprocess.py       # Image preprocessing
│   ├── model.py           # CNN model architecture
│   └── train.py            # Training & evaluation
├── Train.csv              # Training data labels
├── Test.csv               # Test data labels
├── Meta.csv               # Meta data (class samples)
├── Train/                 # Training images (download required)
├── Test/                  # Test images (download required)
└── Meta/                  # Meta images (download required)
```

## Requirements

- Python 3.7+
- See `requirements.txt` for full list

## Installation

1. **Clone the repository**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   
   Download the German Traffic Sign Recognition Benchmark (GTSRB) dataset and extract it so that:
   - Images are in `Train/`, `Test/`, and `Meta/` folders
   - CSV files are in the root directory

## Usage

Run the complete pipeline:

```bash
python main.py
```

The pipeline will:
1. Load training and test data from CSV files
2. Preprocess images (resize to 32x32, normalize)
3. Train the CNN model (10 epochs by default)
4. Evaluate on test data
5. Save the trained model as `traffic_sign_model.h5`
6. Display sample predictions

## Model Architecture

The CNN model consists of:
- 3 Convolutional blocks (Conv2D → MaxPooling2D → Dropout)
- Flatten layer
- Dense layer (256 units)
- Output Dense layer (43 classes with softmax)

```
Conv2D(32) → MaxPool → Dropout(0.25)
Conv2D(64) → MaxPool → Dropout(0.25)
Conv2D(128) → MaxPool → Dropout(0.25)
Flatten → Dense(256) → Dropout(0.5) → Dense(43, softmax)
```

## Configuration

You can modify the following in the source files:

- **Image size:** Edit `IMG_SIZE` in `src/preprocess.py` (default: 32)
- **Epochs:** Change in `main.py` `train_model()` call (default: 10)
- **Batch size:** Change in `main.py` `train_model()` call (default: 32)

## Output Files

- `traffic_sign_model.h5` - Trained Keras model
- `training_history.npy` - Training history (optional)

## Classes

The model classifies 43 traffic sign types including:
- Speed limits (20, 30, 50, 60, 70, 80, 100, 120)
- Stop signs
- Yield signs
- No passing zones
- And more...

## Troubleshooting

**Issue: "Image not found" warnings**
- Make sure you've downloaded and extracted the dataset
- Check that `Train/`, `Test/`, and `Meta/` folders exist

**Issue: Module not found**
- Make sure you're in the correct directory
- Ensure all dependencies are installed: `pip install -r requirements.txt`

**Issue: Out of memory**
- Reduce batch size in `main.py`
- Use a smaller subset of training data

## License

This project is for educational purposes.

## Acknowledgments

- Original dataset: German Traffic Sign Recognition Benchmark (GTSRB)
- Built with TensorFlow/Keras, OpenCV, NumPy, Pandas
