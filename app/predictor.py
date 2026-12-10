"""App-side bridge. Prefer the shared inference module once its API is agreed.

Proposed API: src.inference.load_predictor(path, device='cpu') -> callable(PIL.Image)
returning {'label': str, 'confidence': float in [0,1], 'top3': optional list of
{'label': str, 'confidence': float}}. The local fallback is limited to models
whose architecture exists in this checkout, and never downloads weights.
"""
from pathlib import Path
import math

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from src.dataset import load_label_mapping

ROOT = Path(__file__).resolve().parents[1]


def preprocess(image, config):
    if config.get('resize') != 'aspect_ratio_preserving_pad' or config.get('image_size') != 224:
        raise ValueError('Unsupported checkpoint image preprocessing')
    color = tuple(config['padding_color'])
    method = config.get('resize_interpolation', 'LANCZOS')
    if method != 'LANCZOS':
        raise ValueError('Unsupported resize interpolation')
    image = ImageOps.pad(image.convert('RGB'), (224,224), method=Image.Resampling.LANCZOS,
                         color=color, centering=(0.5,0.5))
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(config['mean'], config['std'])])(image).unsqueeze(0)


def local_predictor(path, device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    mapping = load_label_mapping(ROOT/'config/label_mapping.json')
    if checkpoint['label_mapping'] != mapping or checkpoint['num_classes'] != 21:
        raise ValueError('Checkpoint does not match the repository label mapping')
    name = checkpoint['model_name']
    if name == 'resnet18':
        from src.models.resnet18 import build_resnet18
        model = build_resnet18(pretrained=False)
    elif name == 'cnn':
        from src.models.cnn import BaselineCNN
        model = BaselineCNN()
    else:
        raise ValueError('This model needs the shared src/inference.py integration')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    config = checkpoint['config']
    names = {i: label for label,i in mapping.items()}

    @torch.inference_mode()
    def predict(image):
        logits = model(preprocess(image, config).to(device))
        if logits.shape != (1,21) or not torch.isfinite(logits).all():
            raise ValueError('Invalid model output')
        scores, ids = logits.softmax(dim=1)[0].topk(3)
        top3 = [{'label': names[i], 'confidence': float(score)} for i,score in zip(ids.tolist(), scores.tolist())]
        return {**top3[0], 'top3': top3}
    return predict


def load_predictor(path, device='cpu'):
    try:
        from src.inference import load_predictor as shared_loader
    except ModuleNotFoundError as exc:
        if exc.name != 'src.inference':
            raise
        return local_predictor(path, device)
    except ImportError as exc:
        raise RuntimeError('Agree on the shared inference API described in app/predictor.py') from exc
    return shared_loader(path, device=device)


def validate_prediction(result):
    mapping = load_label_mapping(ROOT/'config/label_mapping.json')
    rows = [result, *result.get('top3', [])]
    for row in rows:
        score = float(row['confidence'])
        if row['label'] not in mapping or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid label or confidence from inference')
    return result
