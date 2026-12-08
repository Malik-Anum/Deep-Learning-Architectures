
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path
import json

from vgg16 import VGG16


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def main():

    # GPU configuration
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    device = torch.device("cuda:0")

    print("PyTorch Version:", torch.__version__)
    print("CUDA Version:", torch.version.cuda)
    print("Using GPU:", torch.cuda.get_device_name(0))

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # Dataset preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    # CIFAR-10 dataset
    train_dataset = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=transform
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # Create model
    model = VGG16(num_classes=10)

    # Weight initialization
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(
                layer.weight,
                mode="fan_out",
                nonlinearity="relu"
            )
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    # Transfer model to GPU
    model = model.to(device)

    print("Model Device:",
          next(model.parameters()).device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 5
    history = []

    # Training loop
    for epoch in range(epochs):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        print(f"\nEpoch [{epoch + 1}/{epochs}]")

        for batch_idx, (images, labels) in enumerate(train_loader):

            # Transfer data to GPU
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward propagation
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Batch {batch_idx + 1}/{len(train_loader)}"
                )

        avg_loss = running_loss / total
        accuracy = 100 * correct / total

        history.append({
            "epoch": epoch + 1,
            "loss": avg_loss,
            "accuracy": accuracy
        })

        print(f"Loss: {avg_loss:.4f}")
        print(f"Training Accuracy: {accuracy:.2f}%")

        # Save progress after each epoch
        torch.save(
            model.state_dict(),
            OUTPUT_DIR / "vgg16_cifar10.pth"
        )

        with open(
            OUTPUT_DIR / "training_history.json", "w"
        ) as f:
            json.dump(history, f, indent=4)

    # Model evaluation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    test_accuracy = 100 * correct / total

    print(f"\nTest Accuracy: {test_accuracy:.2f}%")

    with open(
        OUTPUT_DIR / "test_results.json", "w"
    ) as f:
        json.dump(
            {"test_accuracy": test_accuracy},
            f,
            indent=4
        )

    print("\nVGG-16 GPU training completed!")


if __name__ == "__main__":
    main()
