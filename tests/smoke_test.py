"""Run from repo root: python -m tests.smoke_test (CPU, no real data needed)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from torch import nn

from src.dataset import create_dataloaders
from src.train import fit, make_class_weights, set_seed
from src.evaluate import export_evaluation


def main():
    torch.set_num_threads(1)
    set_seed(42)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "dataset"
        # Synthetic images only: check wiring, not model accuracy.
        for split_index, split in enumerate(("train", "validation", "test")):
            for label in range(21):
                folder = data / split / str(label)
                folder.mkdir(parents=True)
                Image.new("RGB", (224, 224), (label * 11, split_index * 50, 100)).save(folder / "sample.jpg")
        loaders = create_dataloaders(data, batch_size=7, num_workers=0, augmentation=True)
        for split, loader in loaders.items():
            assert len(loader.dataset) == 21
            assert loader.dataset.targets == list(range(21))
            x, y = next(iter(loader))
            assert x.shape == (7, 3, 224, 224)
            assert y.dtype == torch.long
        assert torch.allclose(make_class_weights(loaders["train"].dataset), torch.ones(21))
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 21))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss = nn.CrossEntropyLoss()
        mapping = {f"class_{i}": i for i in range(21)}
        config = {"seed": 42, "image_size": 224, "mean": [0.485, 0.456, 0.406],
                  "std": [0.229, 0.224, 0.225], "augmentation": True, "batch_size": 7}
        _, best = fit(model, loaders, optimizer, loss, "cpu", model_name="smoke_test",
                      output_dir=root / "results", checkpoint_dir=root / "weights",
                      config=config, label_mapping=mapping, epochs=1, patience=1)
        assert best["best_epoch"] == 1 and best["num_samples"] == 21
        metrics = export_evaluation(model, loaders["test"], "cpu", mapping, root / "results",
                                    criterion=loss, measure_latency=True)
        assert metrics["num_samples"] == 21
        for filename in ("history.csv", "config.json", "validation_metrics.json", "test_metrics.json",
                         "classification_report.csv", "confusion_matrix.png", "confusion_matrix.csv",
                         "loss_curve.png", "accuracy_curve.png", "macro_f1_curve.png"):
            assert (root / "results" / filename).is_file(), filename
        assert (root / "weights" / "best_model.pth").is_file()
        print("SHARED PIPELINE SMOKE TEST: PASSED")


if __name__ == "__main__":
    main()
