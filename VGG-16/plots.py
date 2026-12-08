
import json
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from vgg16 import VGG16


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR = BASE_DIR.parent / "data"

# Load training history
with open(OUTPUT_DIR / "training_history.json") as f:
    history = json.load(f)

epochs = [item["epoch"] for item in history]
losses = [item["loss"] for item in history]
accuracies = [item["accuracy"] for item in history]

# Training accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, accuracies, marker="o", color="green")
plt.title("VGG-16 Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.xticks(epochs)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "training_accuracy.png",
    dpi=300
)
plt.close()

# Training loss graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, losses, marker="o", color="red")
plt.title("VGG-16 Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epochs)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "training_loss.png",
    dpi=300
)
plt.close()

# Load trained model
device = torch.device("cuda:0")

model = VGG16(num_classes=10)

model.load_state_dict(
    torch.load(
        OUTPUT_DIR / "vgg16_cifar10.pth",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()

# Test dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

test_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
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

# Generate predictions
all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.tolist())
        all_predictions.extend(
            predictions.cpu().tolist()
        )

# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(10))
)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=test_dataset.classes
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("VGG-16 Confusion Matrix")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)
plt.close()

print("All VGG-16 graphs generated successfully!")
