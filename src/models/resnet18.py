"""ResNet18 transfer learning for the shared 21-class rice dataset."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes=21, pretrained=True):
    """Fine-tune all layers; disable pretrained downloads when restoring a checkpoint."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
