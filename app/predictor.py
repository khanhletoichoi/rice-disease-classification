"""Shared inference bridge with Grad-CAM for the three RiceCare models.
Expected shared contract: load_predictor(path, device='cpu') -> callable(PIL.Image).
Output: label, confidence [0,1], optional top3 (same row schema).
"""
from functools import cached_property
from threading import RLock
import math
import numpy as np
import torch
from PIL import Image, ImageOps
from src.dataset import load_label_mapping
from src.inference import ROOT, preprocess

GRADCAM_MODELS = {'cnn', 'mobilenetv2', 'resnet18'}


def padded_image(image, config):
    if config.get('resize') != 'aspect_ratio_preserving_pad' or config.get('image_size') != 224:
        raise ValueError('Unsupported checkpoint image preprocessing')
    if config.get('resize_interpolation', 'LANCZOS') != 'LANCZOS':
        raise ValueError('Unsupported resize interpolation')
    return ImageOps.pad(image.convert('RGB'), (224, 224), method=Image.Resampling.LANCZOS,
                        color=tuple(config['padding_color']), centering=(0.5, 0.5))


def validate_prediction(result):
    mapping = load_label_mapping(ROOT/'config/label_mapping.json')
    rows = [result, *result.get('top3', [])]
    for row in rows:
        score = float(row['confidence'])
        if row['label'] not in mapping or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid label or confidence from inference')
    top = result.get('top3', [])
    if top and (len(top)>3 or len({x['label'] for x in top}) != len(top)
                or top[0]['label'] != result['label'] or abs(float(top[0]['confidence'])-float(result['confidence']))>1e-6
                or any(float(a['confidence'])<float(b['confidence']) for a,b in zip(top,top[1:]))):
        raise ValueError('Inconsistent top predictions')
    return result


class LocalPredictor:
    def __init__(self, path, device='cpu'):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.mapping = load_label_mapping(ROOT/'config/label_mapping.json')
        if checkpoint['label_mapping'] != self.mapping or checkpoint['num_classes'] != 21:
            raise ValueError('Checkpoint does not match the repository label mapping')
        self.name = checkpoint['model_name']
        if self.name == 'resnet18':
            from src.models.resnet18 import build_resnet18
            model = build_resnet18(pretrained=False)
            self.target_layer = model.layer4[-1]
        elif self.name == 'cnn':
            from src.models.cnn import BaselineCNN
            model = BaselineCNN()
            self.target_layer = model.features[2]
        elif self.name == 'mobilenetv2':
            from src.models.mobilenetv2 import build_mobilenetv2
            model = build_mobilenetv2(pretrained=False)
            self.target_layer = model.features[-1]
        else:
            raise ValueError('This model needs the shared src/inference.py integration')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.model = model.to(device).eval()
        self.config = checkpoint['config']
        self.device = device
        self.names = {i: label for label, i in self.mapping.items()}
        self.lock = RLock()
        self.best_epoch = checkpoint.get('best_epoch')

    def __call__(self, image):
        with self.lock, torch.inference_mode():
            logits = self.model(preprocess(image, self.config).to(self.device))
            if logits.shape != (1,21) or not torch.isfinite(logits).all():
                raise ValueError('Invalid model output')
            scores, ids = logits.softmax(dim=1)[0].topk(3)
            top3 = [{'label': self.names[i], 'confidence': float(s)} for i,s in zip(ids.tolist(), scores.tolist())]
        return {**top3[0], 'top3': top3}

    def gradcam(self, image, label):
        """Return overlay in padded 224x224 model coordinates, plus heatmap."""
        target = self.mapping[label]
        features = []
        with self.lock, torch.enable_grad():
            handle = self.target_layer.register_forward_hook(lambda _, __, output: features.append(output))
            try:
                x = preprocess(image, self.config).to(self.device).requires_grad_(True)
                logits = self.model(x)
                act = features[0]
                grad = torch.autograd.grad(logits[0, target], act)[0]
                cam = (grad.mean(dim=(2,3), keepdim=True)*act).sum(dim=1).relu()[0]
                cam = cam.detach().cpu().numpy()
            finally:
                handle.remove()
        peak = float(cam.max())
        cam = cam/peak if peak > 1e-12 else np.zeros_like(cam)
        heat = Image.fromarray(np.uint8(np.clip(cam, 0, 1)*255)).resize((224,224), Image.Resampling.BILINEAR)
        import cv2
        heat_arr = np.asarray(heat)
        colored = cv2.cvtColor(cv2.applyColorMap(heat_arr, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        base = np.asarray(padded_image(image, self.config), dtype=np.float32)
        alpha = .55*(heat_arr.astype(np.float32)/255)[...,None]
        overlay = np.uint8(np.clip(base*(1-alpha)+colored*alpha, 0,255))
        return Image.fromarray(overlay), heat


class SharedPredictor:
    backend = 'src.inference (shared)'

    def __init__(self, loader, path, device):
        self.predict = loader(path, device=device)
        if not callable(self.predict):
            raise TypeError('Shared load_predictor must return a callable')
        self.path, self.device = path, device
        self.lock = RLock()
        self.explainer = None

    def __call__(self, image):
        with self.lock:
            return validate_prediction(self.predict(image))

    @cached_property
    def model_name(self):
        checkpoint = torch.load(self.path, map_location='cpu', weights_only=True)
        return checkpoint['model_name']

    @property
    def supports_gradcam(self):
        return self.model_name in GRADCAM_MODELS

    def gradcam(self, image, label):
        # Use same checkpoint, independently verify target agrees with shared prediction.
        if not self.supports_gradcam:
            raise ValueError(f'Grad-CAM is not available for {self.model_name}')
        with self.lock:
            if self.explainer is None:
                self.explainer = LocalPredictor(self.path, self.device)
            if self.explainer(image)['label'] != label:
                raise ValueError('Shared and local top-1 differ; check preprocessing before explaining')
            return self.explainer.gradcam(image, label)


def local_predictor(path, device='cpu'):
    return LocalPredictor(path, device)


def load_predictor(path, device='cpu'):
    from src.inference import load_predictor as shared_loader

    return SharedPredictor(shared_loader, path, device)
