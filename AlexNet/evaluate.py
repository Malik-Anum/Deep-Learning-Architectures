
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from pathlib import Path

from alexnet import AlexNet

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

device = torch.device("cpu")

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
    batch_size=32,
    shuffle=False,
    num_workers=0
)

model = AlexNet(num_classes=10).to(device)

model.load_state_dict(
    torch.load(
        OUTPUT_DIR / "alexnet_cifar10.pth",
        map_location=device
    )
)

model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.numpy())

accuracy = sum(
    p == y for p, y in zip(all_predictions, all_labels)
) / len(all_labels) * 100

print(f"AlexNet Test Accuracy: {accuracy:.2f}%")

classes = test_dataset.classes

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(10))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

fig, ax = plt.subplots(figsize=(11, 9))
display.plot(ax=ax, cmap="Blues", xticks_rotation=45)
plt.title("AlexNet Confusion Matrix - CIFAR-10")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("Confusion matrix saved successfully!")
