
import torch
import torch.nn as nn


class LeNet5(nn.Module):

    def __init__(self):
        super(LeNet5, self).__init__()

        # C1: First convolutional layer
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=6,
            kernel_size=5
        )

        # S2: First average pooling layer
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        # C3: Second convolutional layer
        self.conv2 = nn.Conv2d(
            in_channels=6,
            out_channels=16,
            kernel_size=5
        )

        # S4: Second average pooling layer
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        # C5: Third convolutional layer
        self.conv3 = nn.Conv2d(
            in_channels=16,
            out_channels=120,
            kernel_size=5
        )

        # F6: Fully connected layer
        self.fc1 = nn.Linear(120, 84)

        # Output layer: 10 digit classes
        self.fc2 = nn.Linear(84, 10)

        self.tanh = nn.Tanh()

    def forward(self, x):

        x = self.tanh(self.conv1(x))
        x = self.pool1(x)

        x = self.tanh(self.conv2(x))
        x = self.pool2(x)

        x = self.tanh(self.conv3(x))

        x = torch.flatten(x, 1)

        x = self.tanh(self.fc1(x))
        x = self.fc2(x)

        return x


# Create LeNet-5 model
model = LeNet5()

# Test model with a dummy image
sample = torch.randn(1, 1, 32, 32)

output = model(sample)

print("LeNet-5 Architecture:")
print(model)

print("\nInput shape:", sample.shape)
print("Output shape:", output.shape)
print("\nModel created successfully!")
