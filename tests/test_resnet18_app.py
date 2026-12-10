"""Synthetic-only model and inference checks: python -m tests.test_resnet18_app."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torch import nn
from app.predictor import load_predictor, local_predictor, preprocess, validate_prediction
from src.dataset import load_label_mapping
from src.models.resnet18 import build_resnet18


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = build_resnet18(pretrained=False)
    assert model.fc.in_features == 512 and model.fc.out_features == 21
    model.train()
    out = model(torch.randn(2,3,224,224))
    assert out.shape == (2,21)
    loss = nn.CrossEntropyLoss()(out, torch.tensor([0,20]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    config = dict(image_size=224, mean=[.485,.456,.406], std=[.229,.224,.225],
                  resize='aspect_ratio_preserving_pad', padding_color=[128,128,128],
                  resize_interpolation='LANCZOS')
    mapping = load_label_mapping(Path(__file__).resolve().parents[1]/'config/label_mapping.json')
    image = Image.new('RGB',(400,200),'green')
    tensor = preprocess(image, config)
    assert tensor.shape == (1,3,224,224) and torch.isfinite(tensor).all()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'test.pth'
        checkpoint = dict(model_name='resnet18', num_classes=21, model_state_dict=model.state_dict(),
                          config=config, label_mapping=mapping)
        torch.save(checkpoint,path)
        predictor = local_predictor(path)
        result = validate_prediction(predictor(image))
        assert len(result['top3']) == 3
        assert result['label'] == result['top3'][0]['label']
        assert all(result['top3'][i]['confidence'] >= result['top3'][i+1]['confidence'] for i in (0,1))
        # Independent check: preprocessing, softmax and checkpoint restore match model.
        model.eval()
        with torch.inference_mode():
            expected = model(tensor).softmax(1)[0].max().item()
        assert abs(expected - result['confidence']) < 1e-6
        # Check app bridge when shared inference module is absent or compatible.
        assert validate_prediction(load_predictor(path)(image))['label'] in mapping
        checkpoint['label_mapping'] = {**mapping, 'invalid': 21}
        torch.save(checkpoint, path)
        try:
            local_predictor(path)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid mapping must be rejected')
    print('RESNET18 + APP INFERENCE SMOKE TEST: PASSED (synthetic data only)')


if __name__ == '__main__':
    main()
