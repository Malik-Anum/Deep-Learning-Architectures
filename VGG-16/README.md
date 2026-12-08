
# VGG-16 Architecture Implementation

## Overview

This project implements a lightweight VGG-16 convolutional
neural network using PyTorch for image classification on
the CIFAR-10 dataset.

The model was trained locally using an NVIDIA RTX A4500
GPU with CUDA-enabled PyTorch.

## Network Architecture

![VGG-16 Architecture](outputs/architecture.png)

The architecture consists of:

- 13 convolutional layers
- 5 max-pooling layers
- 3 fully connected layers
- ReLU activation functions
- Dropout regularization
- 10 output classes

This implementation uses reduced channel sizes compared
to the original VGG-16 architecture.

## Dataset

CIFAR-10 contains 60,000 color images belonging to 10 classes.

- Training images: 50,000
- Testing images: 10,000
- Image size: 32 x 32 x 3
- Number of classes: 10

## Hardware and Software Configuration

| Component | Configuration |
|---|---|
| Operating System | Windows |
| GPU | NVIDIA RTX A4500 |
| GPU Memory | 20 GB |
| Python | 3.12 |
| Framework | PyTorch 2.6.0 |
| CUDA Runtime | 12.6 |
| Development Environment | Visual Studio Code |

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 5 |
| Batch Size | 64 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Conv Weight Initialization | Kaiming |
| Training Device | CUDA GPU |

## Final Results

| Metric | Result |
|---|---|
| Training Accuracy | 63.79% |
| Testing Accuracy | 63.95% |
| Training Loss | 1.0322 |
| Completed Epochs | 5 |

## Training Accuracy

![Training Accuracy](outputs/training_accuracy.png)

## Training Loss

![Training Loss](outputs/training_loss.png)

## Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

## Project Structure

```text
VGG-16/
├── vgg16.py
├── train.py
├── plots.py
├── architecture.py
├── README.md
└── outputs/
    ├── architecture.png
    ├── training_accuracy.png
    ├── training_loss.png
    ├── confusion_matrix.png
    ├── training_history.json
    └── test_results.json
```

## How to Run

Install CUDA-enabled PyTorch:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
```

Install additional libraries:

```bash
pip install matplotlib pandas scikit-learn
```

Run the model architecture:

```bash
python vgg16.py
```

Train the model:

```bash
python train.py
```

Generate result graphs:

```bash
python plots.py
```

Generate the architecture diagram:

```bash
python architecture.py
```

## Conclusion

The lightweight VGG-16 model was successfully implemented
and trained locally using GPU acceleration. After five
epochs, the model achieved a test accuracy of 63.95%
on the CIFAR-10 dataset.

## Reference

Simonyan, K., & Zisserman, A. (2015).
Very Deep Convolutional Networks for Large-Scale Image
Recognition.

https://arxiv.org/abs/1409.1556
