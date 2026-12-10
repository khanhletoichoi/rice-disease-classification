"""Baseline CNN for 21-class rice image classification."""

from torch import nn


def _conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


class BaselineCNN(nn.Module):
    """Map RGB images of shape [B, 3, 224, 224] to raw class logits."""

    def __init__(self, num_classes=21):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, images):
        return self.classifier(self.features(images))
