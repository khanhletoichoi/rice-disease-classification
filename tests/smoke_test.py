"""Run from repo root: python -m tests.smoke_test (CPU, no real data needed)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from torch import nn

from src.dataset import RiceDataset, create_dataloaders, load_label_mapping
from src.train import fit, make_class_weights, set_seed
from src.evaluate import export_evaluation
from src.models.cnn import BaselineCNN


def check_baseline_cnn():
    model = BaselineCNN()
    model.eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 21)

    model.train()
    logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 21)
    loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 20]))
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def main():
    torch.set_num_threads(1)
    set_seed(42)
    check_baseline_cnn()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "dataset"
        # Synthetic images only: check wiring, not model accuracy.
        for split_index, split in enumerate(("train", "validation", "test")):
            for label in range(21):
                folder = data / split / str(label)
                folder.mkdir(parents=True)
                Image.new("RGB", (224, 224), (label * 11, split_index * 50, 100)).save(folder / "sample.jpg")
        sample = data / "train" / "0" / "sample.jpg"
        sample.unlink()
        try:
            RiceDataset(data, "train")
        except ValueError as error:
            assert str(sample.parent) in str(error)
        else:
            raise AssertionError("An empty class folder must be rejected")
        Image.new("RGB", (32, 32)).save(sample)
        try:
            RiceDataset(data, "train")[0]
        except ValueError as error:
            assert str(sample) in str(error)
        else:
            raise AssertionError("An incorrectly sized image must be rejected")
        Image.new("RGB", (224, 224)).save(sample)

        loaders = create_dataloaders(data, batch_size=7, num_workers=0, augmentation=True)
        plain_loaders = create_dataloaders(data, batch_size=7, num_workers=0)
        for split, loader in loaders.items():
            assert len(loader.dataset) == 21
            assert loader.dataset.targets == list(range(21))
            x, y = next(iter(loader))
            assert x.shape == (7, 3, 224, 224)
            assert y.dtype == torch.long
            if split != "train":
                plain_x, plain_y = next(iter(plain_loaders[split]))
                assert torch.equal(x, plain_x) and torch.equal(y, plain_y)
        assert torch.allclose(make_class_weights(loaders["train"].dataset), torch.ones(21))
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 21))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss = nn.CrossEntropyLoss()
        mapping = load_label_mapping(Path(__file__).resolve().parents[1] / "config/label_mapping.json")
        config = {"seed": 42, "image_size": 224, "mean": [0.485, 0.456, 0.406],
                  "std": [0.229, 0.224, 0.225], "augmentation": True, "batch_size": 7}
        fit_loaders = {split: loaders[split] for split in ("train", "validation")}
        history, best = fit(model, fit_loaders, optimizer, loss, "cpu", model_name="smoke_test",
                            output_dir=root / "results", checkpoint_dir=root / "weights",
                            config=config, label_mapping=mapping, epochs=3, patience=2)
        best_row = history.loc[history["val_macro_f1"].idxmax()]
        assert best["best_epoch"] == best_row["epoch"] and best["num_samples"] == 21
        metrics = export_evaluation(model, loaders["test"], "cpu", mapping, root / "results",
                                    criterion=loss, measure_latency=True)
        assert metrics["num_samples"] == 21
        assert metrics["inference_latency"]["num_images"] == 21
        for filename in ("history.csv", "config.json", "validation_metrics.json", "test_metrics.json",
                         "classification_report.csv", "confusion_matrix.png", "confusion_matrix.csv",
                         "loss_curve.png", "accuracy_curve.png", "macro_f1_curve.png"):
            assert (root / "results" / filename).is_file(), filename
        checkpoint = torch.load(root / "weights" / "best_model.pth",
                                map_location="cpu", weights_only=True)
        assert checkpoint["label_mapping"] == mapping
        assert checkpoint["validation_metrics"] == best
        assert all(torch.equal(tensor, checkpoint["model_state_dict"][name])
                   for name, tensor in model.state_dict().items())
        print("SHARED PIPELINE SMOKE TEST: PASSED")


if __name__ == "__main__":
    main()
