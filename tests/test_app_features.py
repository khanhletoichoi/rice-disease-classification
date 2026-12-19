"""Run python -m tests.test_app_features from the repo root."""
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from types import ModuleType
from unittest.mock import patch
import sys
import unittest
import numpy as np
from PIL import Image
import torch
from app.quality import assess, decode_image, decide
from app.checkpoint import sha256, resolve_checkpoint
from app.dashboard import comparison, read_runs
from app.predictor import load_predictor, validate_prediction
from src.models.cnn import BaselineCNN
from src.models.mobilenetv2 import build_mobilenetv2
from src.models.resnet18 import build_resnet18
from src.dataset import load_label_mapping

ROOT = Path(__file__).resolve().parents[1]

class AppFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.mapping = load_label_mapping(ROOT/'config/label_mapping.json')
        cls.image = Image.fromarray(np.random.default_rng(42).integers(0,256,(224,224,3),dtype=np.uint8))

    def test_decode_and_quality(self):
        buf = BytesIO(); self.image.save(buf,format='PNG')
        self.assertTrue(assess(decode_image(buf.getvalue()))['passed'])
        self.assertFalse(assess(Image.new('RGB',(224,224),'black'))['passed'])
        self.assertFalse(assess(Image.new('RGB',(80,80),'white'))['passed'])
        for invalid in [b'',b'not an image',b'x'*(10*1024*1024+1)]:
            with self.assertRaises((ValueError,OSError)): decode_image(invalid)
        buf = BytesIO(); self.image.save(buf,format='GIF')
        with self.assertRaises(ValueError): decode_image(buf.getvalue())

    def test_threshold(self):
        self.assertFalse(decide({'confidence':.69},.70))
        self.assertTrue(decide({'confidence':.70},.70))
        self.assertTrue(decide({'confidence':.99},.70))
        with self.assertRaises(ValueError): decide({'confidence':.99},1.1)

    def test_shared_contract(self):
        mod = ModuleType('src.inference')
        mod.load_predictor = lambda path,device: lambda im: {'label':'Healthy','confidence':.8,'top3':[{'label':'Healthy','confidence':.8}]}
        with patch.dict(sys.modules,{'src.inference':mod}):
            p = load_predictor('dummy.pth')
            self.assertEqual(p.backend,'src.inference (shared)')
            self.assertEqual(p(self.image)['label'],'Healthy')
        with self.assertRaises(ValueError): validate_prediction({'label':'Healthy','confidence':float('nan')})
        with self.assertRaises(ValueError): validate_prediction({'label':'Healthy','confidence':.9,'top3':[{'label':'K','confidence':.9}]})

    def test_gradcam_checkpoint(self):
        configs = (
            ('cnn', BaselineCNN),
            ('mobilenetv2', lambda: build_mobilenetv2(pretrained=False)),
            ('resnet18', lambda: build_resnet18(pretrained=False)),
        )
        config = dict(image_size=224, resize='aspect_ratio_preserving_pad', padding_color=[128]*3,
                      mean=[.485, .456, .406], std=[.229, .224, .225])
        with TemporaryDirectory() as directory:
            for name, build in configs:
                with self.subTest(model=name):
                    path = Path(directory) / f'{name}.pth'
                    torch.save(dict(model_name=name, num_classes=21, model_state_dict=build().state_dict(),
                                    label_mapping=self.mapping, config=config), path)
                    predictor = load_predictor(path)
                    first = predictor(self.image)
                    self.assertTrue(predictor.supports_gradcam)
                    overlay, heat = predictor.gradcam(self.image, first['label'])
                    self.assertEqual(overlay.size, (224, 224))
                    self.assertEqual(heat.size, (224, 224))
                    self.assertEqual(first, predictor(self.image))
                    self.assertFalse(predictor.explainer.target_layer._forward_hooks)
                    self.assertTrue(all(p.grad is None for p in predictor.explainer.model.parameters()))

    def test_cloud_download_integrity(self):
        with TemporaryDirectory() as d:
            root = Path(d); origin = root/'origin'; origin.write_bytes(b'fixture')
            digest = sha256(origin)
            mod = ModuleType('gdown')
            def download(id,output,quiet): Path(output).write_bytes(origin.read_bytes()); return output
            mod.download = download
            with patch.dict(sys.modules,{'gdown':mod}):
                path = root/'checkpoints'/'best_model.pth'
                with self.assertRaises(ValueError): resolve_checkpoint(path,'id','0'*64)
                self.assertFalse(path.exists())
                self.assertEqual(resolve_checkpoint(path,'id',digest),path)
                self.assertEqual(resolve_checkpoint(path,'',digest),path)
                path.write_bytes(b'bad')
                with self.assertRaises(ValueError): resolve_checkpoint(path,'id',digest)
                with self.assertRaises(FileNotFoundError): resolve_checkpoint(root/'missing.pth')

    def test_dashboard(self):
        runs=read_runs(ROOT/'results')
        df=comparison(runs)
        self.assertTrue(any(df['Run'].str.startswith('Baseline CNN /')))
        self.assertTrue(any(df['Run'].str.startswith('ResNet18 /')))
        mobile = df[df['Run'].str.startswith('MobileNetV2 /')]
        self.assertEqual(mobile['Run'].tolist(), ['MobileNetV2 / aug'])
        self.assertAlmostEqual(mobile['Accuracy'].iloc[0], 98.912280702, places=5)
        row=df[df['Run'].str.contains('finetune-20261210T162516405498Z')].iloc[0]
        self.assertAlmostEqual(row['Accuracy'],97.649122807,places=5)
        self.assertEqual(row['Test N'],2850)

if __name__=='__main__': unittest.main(verbosity=2)
