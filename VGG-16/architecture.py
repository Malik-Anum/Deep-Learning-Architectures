
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(exist_ok=True)

layers = [
    ("Input", "32 x 32 x 3", "#95A5A6"),
    ("Conv x 2\n32 Filters", "32 x 32 x 32", "#3498DB"),
    ("MaxPool", "16 x 16 x 32", "#F39C12"),
    ("Conv x 2\n64 Filters", "16 x 16 x 64", "#3498DB"),
    ("MaxPool", "8 x 8 x 64", "#F39C12"),
    ("Conv x 3\n128 Filters", "8 x 8 x 128", "#3498DB"),
    ("MaxPool", "4 x 4 x 128", "#F39C12"),
    ("Conv x 3\n256 Filters", "4 x 4 x 256", "#3498DB"),
    ("MaxPool", "2 x 2 x 256", "#F39C12"),
    ("Conv x 3\n256 Filters", "2 x 2 x 256", "#3498DB"),
    ("MaxPool", "1 x 1 x 256", "#F39C12"),
    ("Flatten", "256", "#95A5A6"),
    ("FC 1", "256", "#9B59B6"),
    ("FC 2", "128", "#9B59B6"),
    ("FC 3", "10", "#9B59B6"),
    ("Output", "10 Classes", "#27AE60")
]

fig, ax = plt.subplots(figsize=(25, 6))

for i, (name, shape, color) in enumerate(layers):

    x = i * 1.6

    box = FancyBboxPatch(
        (x, 1.5), 1.3, 2.2,
        boxstyle="round,pad=0.05",
        facecolor=color,
        edgecolor="black",
        linewidth=1.2
    )

    ax.add_patch(box)

    ax.text(
        x + 0.65, 2.6, name,
        ha="center", va="center",
        fontsize=10, color="white",
        fontweight="bold"
    )

    ax.text(
        x + 0.65, 1.1, shape,
        ha="center", fontsize=9
    )

    if i < len(layers) - 1:
        ax.annotate(
            "",
            xy=(x + 1.6, 2.6),
            xytext=(x + 1.3, 2.6),
            arrowprops=dict(arrowstyle="->", lw=1.5)
        )

ax.set_xlim(-0.5, len(layers) * 1.6)
ax.set_ylim(0, 5)
ax.axis("off")

plt.title(
    "VGG-16 Architecture for CIFAR-10",
    fontsize=22,
    fontweight="bold"
)

plt.figtext(
    0.5, 0.08,
    "13 Convolutional Layers | 5 Max Pooling Layers | "
    "3 Fully Connected Layers",
    ha="center", fontsize=14
)

plt.savefig(
    output_dir / "architecture.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("VGG-16 architecture diagram generated successfully!")
