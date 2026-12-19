"""CPU smoke check of real checkpoints and repository demo images.

Run python -m tests.test_app_demo after installing app dependencies.
This checks the application contract, not independent model accuracy.
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RealDemoTests(unittest.TestCase):
    def test_three_real_checkpoints(self):
        import torch
        from app.demo_samples import discover_samples
        from app.predictor import load_predictor
        from app.quality import assess, decode_image
        from src.dataset import load_label_mapping

        torch.set_num_threads(1)
        mapping = load_label_mapping(ROOT / "config/label_mapping.json")
        names = {index: name for name, index in mapping.items()}
        samples = discover_samples(ROOT / "sample", mapping)
        images = {}
        for index, path in samples.items():
            image = decode_image(path.read_bytes())
            quality = assess(image)
            if quality["passed"]:
                images[index] = image
            else:
                print(f"Demo class {index:02d} blocked: {', '.join(quality['issues'])}")
        self.assertTrue(images, "At least one demo image must pass quality screening")
        # Prefer the documented brown-spot example; otherwise use a passing sample.
        sample_id = 6 if 6 in images else next(iter(images))
        image = images[sample_id]
        for name in ("cnn", "mobilenetv2", "resnet18"):
            with self.subTest(model=name):
                path = ROOT / "checkpoints" / name / "best_model.pth"
                self.assertTrue(path.is_file(), f"Missing actual checkpoint: {path}")
                predictor = load_predictor(path, device="cpu")
                self.assertEqual(predictor.model_name, name)
                self.assertEqual(predictor.backend, "src.inference (shared)")
                result = predictor(image)
                self.assertEqual(len(result["top3"]), 3)
                self.assertTrue(predictor.supports_gradcam)
                overlay, heatmap = predictor.gradcam(image, result["label"])
                self.assertEqual(overlay.size, (224, 224))
                self.assertEqual(heatmap.size, (224, 224))
                self.assertEqual(result, predictor(image))
                print(f"{name}: source={names[sample_id]!r}, prediction={result['label']!r}, "
                      f"softmax={result['confidence']:.2%}, Grad-CAM OK")
                # Different top-1 from the source label is a prediction error, not a broken pipeline.


if __name__ == "__main__":
    unittest.main(verbosity=2)
