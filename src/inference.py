"""Shared inference for trusted rice classification checkpoints."""

from pathlib import Path

import torch
from PIL import Image, ImageOps

from src.dataset import IMAGE_SIZE, NUM_CLASSES, get_transforms, load_label_mapping
from src.models.cnn import BaselineCNN
from src.models.mobilenetv2 import build_mobilenetv2
from src.models.resnet18 import build_resnet18

ROOT = Path(__file__).resolve().parents[1]


def _image_transform(config):
    if config.get("resize") != "aspect_ratio_preserving_pad" or config.get("image_size") != IMAGE_SIZE:
        raise ValueError("Unsupported checkpoint image preprocessing")
    if config.get("resize_interpolation", "LANCZOS") != "LANCZOS":
        raise ValueError("Unsupported resize interpolation")

    color = tuple(config["padding_color"])
    _, normalize = get_transforms(mean=config["mean"], std=config["std"])

    def transform(image):
        image = ImageOps.pad(
            image.convert("RGB"),
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.LANCZOS,
            color=color,
        )
        return normalize(image).unsqueeze(0)

    return transform


def preprocess(image, config):
    return _image_transform(config)(image)


def _build_model(name):
    if name == "cnn":
        return BaselineCNN()
    if name == "mobilenetv2":
        return build_mobilenetv2(pretrained=False)
    if name == "resnet18":
        return build_resnet18(pretrained=False)
    raise ValueError(f"Unsupported checkpoint model: {name}")


def load_predictor(path, device="cpu"):
    """Return a PIL-to-prediction callable with label, confidence and top three."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    mapping = load_label_mapping(ROOT / "config/label_mapping.json")
    if checkpoint["label_mapping"] != mapping or checkpoint["num_classes"] != NUM_CLASSES:
        raise ValueError("Checkpoint does not match the repository label mapping")

    model = _build_model(checkpoint["model_name"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    transform = _image_transform(checkpoint["config"])
    names = {index: label for label, index in mapping.items()}

    @torch.inference_mode()
    def predict(image):
        logits = model(transform(image).to(device))
        if logits.shape != (1, NUM_CLASSES) or not torch.isfinite(logits).all():
            raise ValueError("Invalid model output")
        scores, indices = logits.softmax(dim=1)[0].topk(3)
        top3 = [
            {"label": names[index], "confidence": score}
            for index, score in zip(indices.tolist(), scores.tolist())
        ]
        return {**top3[0], "top3": top3}

    return predict
