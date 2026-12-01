
import matplotlib.pyplot as plt
from pathlib import Path

# Actual results from our LeNet-5 training
epochs = [1, 2, 3, 4, 5]

training_accuracy = [88.54, 97.31, 98.17, 98.56, 98.75]
training_loss = [0.3887, 0.0891, 0.0613, 0.0483, 0.0413]

# Create output folder
output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(exist_ok=True)

# 1. Training Accuracy Graph
plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    training_accuracy,
    marker="o",
    linewidth=2,
    label="Training Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("LeNet-5 Training Accuracy")
plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(output_dir / "training_accuracy.png", dpi=300)
plt.close()


# 2. Training Loss Graph
plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    training_loss,
    marker="o",
    linewidth=2,
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("LeNet-5 Training Loss")
plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(output_dir / "training_loss.png", dpi=300)
plt.close()

print("Both graphs created successfully!")
print("Saved in:", output_dir)
