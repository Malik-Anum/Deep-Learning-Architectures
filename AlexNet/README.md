
# AlexNet Implementation Using PyTorch

## 1. Project Overview

This project implements a compact AlexNet-inspired Convolutional Neural Network (CNN) using PyTorch for image classification on the CIFAR-10 dataset.

## 2. Objectives

- Understand deep CNN architecture.
- Implement five convolutional layers.
- Learn ReLU activation and Max Pooling.
- Apply Dropout for regularization.
- Train and evaluate an image classification model.

## 3. Architecture

The model consists of:

- Five convolutional layers
- ReLU activation functions
- Three Max Pooling operations
- Two Dropout layers
- Fully connected classification layers
- 10 output classes

Note: This is a compact CIFAR-10-adapted AlexNet-inspired architecture, not an exact reproduction of the original ImageNet AlexNet.

## 4. Dataset

CIFAR-10 Dataset:

- Training images: 50,000
- Testing images: 10,000
- Image dimensions: 32 × 32
- Channels: RGB (3)
- Classes: 10

## 5. Technologies Used

- Python
- PyTorch
- Torchvision
- Matplotlib
- Scikit-learn
- Git and GitHub

## 6. Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 5 |
| Batch Size | 32 |
| Optimizer | SGD |
| Learning Rate | 0.01 |
| Momentum | 0.9 |
| Loss Function | Cross Entropy |
| Device | CPU |

## 7. Experimental Results

The model was trained for five epochs and evaluated on 10,000 unseen CIFAR-10 images.

Add the final test accuracy from evaluate.py here.

### Training Accuracy

![Training Accuracy](outputs/training_accuracy.png)

### Training Loss

![Training Loss](outputs/training_loss.png)

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

## 8. Project Structure

```text
AlexNet/
├── alexnet.py
├── train.py
├── evaluate.py
├── plot_results.py
├── README.md
└── outputs/
    ├── alexnet_cifar10.pth
    ├── training_history.json
    ├── training_accuracy.png
    ├── training_loss.png
    └── confusion_matrix.png
```

## 9. Future Improvements

- Experiment with different optimizers.
- Improve classification accuracy.
- Perform class-wise performance analysis.
- Compare with other CNN architectures.
- Experiment with data augmentation.

## 10. Project Status

AlexNet-inspired architecture implementation, training, and evaluation completed.
