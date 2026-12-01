
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from pathlib import Path

from lenet5 import LeNet5


# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR.parent / "outputs" / "lenet5_mnist.pth"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Device
device = torch.device("cpu")


# 3. MNIST test dataset
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_dataset = datasets.MNIST(
    root=str(BASE_DIR.parent / "data"),
    train=False,
    download=False,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)


# 4. Load trained model
model = LeNet5().to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()


# 5. Generate predictions
all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.numpy())


# 6. Calculate accuracy
correct = sum(
    p == y for p, y in zip(all_predictions, all_labels)
)

accuracy = 100 * correct / len(all_labels)

print(f"Test Accuracy: {accuracy:.2f}%")


# 7. Create confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(10))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(10))
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True
)

plt.title("LeNet-5 Confusion Matrix - MNIST")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrix saved successfully!")
