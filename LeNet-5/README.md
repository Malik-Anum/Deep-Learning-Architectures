
# LeNet-5: Handwritten Digit Recognition Using PyTorch

## 1. Project Overview

This project implements a LeNet-5-inspired Convolutional Neural Network (CNN) using PyTorch for handwritten digit recognition.

The model is trained and evaluated on the MNIST dataset, which contains grayscale handwritten digit images from 0 to 9.

## 2. Objectives

- Understand the fundamental concepts of Convolutional Neural Networks.
- Implement convolutional and average pooling layers.
- Train a CNN using PyTorch.
- Evaluate model performance on unseen test data.
- Visualize training accuracy, loss, and classification performance.

## 3. Architecture

The implemented network consists of:

| Layer | Configuration |
|---|---|
| Input | 1 × 32 × 32 |
| C1 | 6 filters, 5 × 5 convolution |
| S2 | 2 × 2 Average Pooling |
| C3 | 16 filters, 5 × 5 convolution |
| S4 | 2 × 2 Average Pooling |
| C5 | 120 filters, 5 × 5 convolution |
| F6 | 84 neurons |
| Output | 10 classes |

Tanh activation is used in the hidden layers.

Note: This is a LeNet-5-inspired implementation with standard fully connected convolutional connections, rather than an exact reproduction of every original architectural connection.

## 4. Dataset

**MNIST Handwritten Digit Dataset**

- Training images: 60,000
- Testing images: 10,000
- Image format: Grayscale
- Original image size: 28 × 28 pixels
- Model input size: 32 × 32 pixels
- Number of classes: 10

Images are resized and normalized before training.

## 5. Technologies Used

- Python 3.12
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Scikit-learn

## 6. Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 5 |
| Batch Size | 64 |
| Optimizer | SGD |
| Learning Rate | 0.01 |
| Momentum | 0.9 |
| Loss Function | Cross Entropy |
| Device | CPU |

## 7. Results

### Training Performance

| Epoch | Training Loss | Training Accuracy |
|---|---:|---:|
| 1 | 0.3887 | 88.54% |
| 2 | 0.0891 | 97.31% |
| 3 | 0.0613 | 98.17% |
| 4 | 0.0483 | 98.56% |
| 5 | 0.0413 | 98.75% |

**Final Test Accuracy: 98.76%**

### Training Accuracy

![Training Accuracy](outputs/training_accuracy.png)

### Training Loss

![Training Loss](outputs/training_loss.png)

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

## 8. Project Structure

```text
Deep_Learning_Architectures/
│
├── data/
├── outputs/
│   └── lenet5_mnist.pth
│
└── LeNet-5/
    ├── .venv/
    ├── lenet5.py
    ├── train.py
    ├── evaluate.py
    ├── plot_results.py
    ├── README.md
    └── outputs/
        ├── training_accuracy.png
        ├── training_loss.png
        └── confusion_matrix.png
```

## 9. How to Run

Install the required dependencies:

```bash
pip install torch torchvision matplotlib scikit-learn
```

Run the model:

```bash
python LeNet-5/lenet5.py
```

Train the model:

```bash
python LeNet-5/train.py
```

Evaluate the model:

```bash
python LeNet-5/evaluate.py
```

Generate training graphs:

```bash
python LeNet-5/plot_results.py
```

## 10. Future Improvements

- Experiment with different optimizers and learning rates.
- Compare model performance across different epochs.
- Analyze class-wise precision, recall, and F1-score.
- Experiment with additional CNN architectures.
- Compare LeNet-5 with AlexNet, VGG, and ResNet.

## 11. Author

Deep Learning Architectures Implementation Project

**Framework:** PyTorch

**Project:** CNN Architecture Implementation and Evaluation

