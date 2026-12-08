
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from pathlib import Path

output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(28, 7))

layers = [
    ("Input", "32 x 32 x 3", 3.0, 0.4, "#94A3B8"),
    ("Conv x 2", "32 x 32 x 32", 3.0, 0.7, "#3498DB"),
    ("MaxPool 1", "16 x 16 x 32", 2.5, 0.7, "#F39C12"),
    ("Conv x 2", "16 x 16 x 64", 2.5, 0.9, "#3498DB"),
    ("MaxPool 2", "8 x 8 x 64", 2.0, 0.9, "#F39C12"),
    ("Conv x 3", "8 x 8 x 128", 2.0, 1.2, "#3498DB"),
    ("MaxPool 3", "4 x 4 x 128", 1.5, 1.2, "#F39C12"),
    ("Conv x 3", "4 x 4 x 256", 1.5, 1.5, "#3498DB"),
    ("MaxPool 4", "2 x 2 x 256", 1.1, 1.5, "#F39C12"),
    ("Conv x 3", "2 x 2 x 256", 1.1, 1.5, "#3498DB"),
    ("MaxPool 5", "1 x 1 x 256", 0.7, 1.5, "#F39C12"),
    ("Flatten", "256", 2.5, 0.2, "#64748B"),
    ("FC 1", "256", 2.0, 0.3, "#9B59B6"),
    ("FC 2", "128", 1.5, 0.3, "#9B59B6"),
    ("FC 3", "10", 0.9, 0.3, "#27AE60")
]

spacing = 2.2

for i, (name, shape, h, depth, color) in enumerate(layers):

    x = i * spacing
    y = 3 - h / 2

    w = 0.65
    d = depth * 0.5

    # Front face
    ax.add_patch(Rectangle(
        (x, y), w, h,
        facecolor=color,
        edgecolor="black",
        linewidth=1
    ))

    # Top face
    ax.add_patch(Polygon([
        (x, y + h),
        (x + d, y + h + d),
        (x + w + d, y + h + d),
        (x + w, y + h)
    ], facecolor=color, alpha=0.65,
       edgecolor="black"))

    # Side face
    ax.add_patch(Polygon([
        (x + w, y),
        (x + w + d, y + d),
        (x + w + d, y + h + d),
        (x + w, y + h)
    ], facecolor=color, alpha=0.8,
       edgecolor="black"))

    ax.text(
        x + w / 2, 0.95,
        name,
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

    ax.text(
        x + w / 2, 0.5,
        shape,
        ha="center",
        fontsize=9
    )

    if i < len(layers) - 1:

        ax.annotate(
            "",
            xy=((i + 1) * spacing - 0.1, 3),
            xytext=(x + w + d + 0.1, 3),
            arrowprops=dict(
                arrowstyle="->",
                linewidth=1.5,
                color="#475569"
            )
        )

ax.set_xlim(-1, len(layers) * spacing)
ax.set_ylim(0, 6)
ax.axis("off")

plt.title(
    "VGG-16 Architecture for CIFAR-10",
    fontsize=24,
    fontweight="bold",
    pad=20
)

plt.figtext(
    0.5, 0.09,
    "13 Convolutional Layers | 5 Max Pooling Layers | "
    "3 Fully Connected Layers | 10 Output Classes",
    ha="center",
    fontsize=14
)

plt.savefig(
    output_dir / "architecture.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("VGG-16 3D architecture diagram generated successfully!")
