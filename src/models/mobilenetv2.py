"""MobileNetV2 transfer learning for the shared rice dataset."""

from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

PRETRAINED_WEIGHTS = MobileNet_V2_Weights.IMAGENET1K_V2


def build_mobilenetv2(num_classes=21, pretrained=True):
    """Return raw logits and allow offline checkpoint restoration."""
    model = mobilenet_v2(weights=PRETRAINED_WEIGHTS if pretrained else None)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model
