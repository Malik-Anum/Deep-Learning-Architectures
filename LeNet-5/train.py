
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from pathlib import Path

from lenet5 import LeNet5


# 1. Set device
device = torch.device("cpu")

print("Using device:", device)


# 2. Prepare MNIST dataset
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# 3. Download training and testing datasets
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# 4. Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)


# 5. Initialize LeNet-5
model = LeNet5().to(device)

# 6. Define loss function and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9
)


# 7. Training function
def train_model(epochs):

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        average_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {average_loss:.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )


# 8. Testing function
def evaluate_model():

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(f"\nTest Accuracy: {accuracy:.2f}%")

    return accuracy


# 9. Start training
if __name__ == "__main__":

    print("\nStarting LeNet-5 Training...\n")

    train_model(epochs=5)

    test_accuracy = evaluate_model()

    # 10. Save trained model
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        output_dir / "lenet5_mnist.pth"
    )

    print("\nModel saved successfully!")
    print("Saved at: outputs/lenet5_mnist.pth")
