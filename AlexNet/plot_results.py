
import json
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

# Load actual training history
history_file = OUTPUT_DIR / "training_history.json"

with open(history_file, "r") as file:
    history = json.load(file)

epochs = [item["epoch"] for item in history]
accuracy = [item["accuracy"] for item in history]
loss = [item["loss"] for item in history]

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, accuracy, marker="o", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Training Accuracy (%)")
plt.title("AlexNet Training Accuracy - CIFAR-10")
plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "training_accuracy.png", dpi=300)
plt.close()

# Loss graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, loss, marker="o", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("AlexNet Training Loss - CIFAR-10")
plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "training_loss.png", dpi=300)
plt.close()

print("AlexNet graphs generated successfully!")
print("Saved in:", OUTPUT_DIR)
