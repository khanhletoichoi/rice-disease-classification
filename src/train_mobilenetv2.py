"""Train and evaluate MobileNetV2 with the shared rice classification pipeline."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from src.dataset import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES
from src.evaluate import export_evaluation
from src.models.mobilenetv2 import PRETRAINED_WEIGHTS, build_mobilenetv2
from src.train import fit, make_class_weights, set_seed
from src.train_resnet18 import DEFAULTS, REVISION, checked_loaders


def train_run(
    dataset_root,
    run_dir,
    *,
    batch_size=DEFAULTS["batch_size"],
    epochs=DEFAULTS["epochs"],
    lr=1e-4,
    patience=DEFAULTS["early_stopping_patience"],
    augmentation=True,
    class_weights=False,
    workers=2,
    device="cuda",
):
    """Train a single configuration and select its checkpoint on Validation."""
    device = torch.device(device)
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"Use a new run directory: {run_dir}")
    if min(batch_size, epochs, patience) < 1 or not 0 < lr < float("inf") or workers < 0:
        raise ValueError("Invalid training settings")

    config = {
        "seed": DEFAULTS["seed"],
        "image_size": IMAGE_SIZE,
        "batch_size": batch_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "augmentation": augmentation,
        "architecture": "mobilenetv2",
        "pretrained": True,
        "pretrained_weights": PRETRAINED_WEIGHTS.name,
        "freezing": "none",
        "dropout": 0.2,
        "learning_rate": lr,
        "use_class_weights": class_weights,
        "scheduler": None,
        "dataset_revision": REVISION,
        "resize": "aspect_ratio_preserving_pad",
        "padding_color": [128, 128, 128],
        "resize_interpolation": "LANCZOS",
        "num_workers": workers,
        "augmentation_operations": [
            "RandomHorizontalFlip(p=0.5)",
            "RandomRotation(10, fill=128)",
            "ColorJitter(0.1, 0.1, 0.1)",
        ] if augmentation else [],
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }

    set_seed(config["seed"])
    # Use the same fixed split and label mapping checks as ResNet18.
    mapping, loaders = checked_loaders(dataset_root, config, device, workers)
    model = build_mobilenetv2(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    weights = make_class_weights(loaders["train"].dataset) if class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    history, best = fit(
        model,
        {split: loaders[split] for split in ("train", "validation")},
        optimizer,
        criterion,
        device,
        model_name="mobilenetv2",
        output_dir=run_dir / "results",
        checkpoint_dir=run_dir / "checkpoints",
        config=config,
        label_mapping=mapping,
        epochs=epochs,
        patience=patience,
        report_epoch_time=True,
    )
    print("Validation:", json.dumps(best, indent=2))
    print("Checkpoint:", run_dir / "checkpoints/best_model.pth")
    return history, best


def evaluate_run(dataset_root, run_dir, *, workers=2, device="cuda", measure_latency=False):
    """Evaluate the final configuration after comparing Validation Macro-F1."""
    run_dir = Path(run_dir)
    output_dir = run_dir / "results"
    if (output_dir / "test_metrics.json").exists():
        raise FileExistsError("Test evaluation already exists for this run")

    device = torch.device(device)
    checkpoint = torch.load(
        run_dir / "checkpoints/best_model.pth", map_location="cpu", weights_only=True
    )
    if checkpoint["model_name"] != "mobilenetv2" or checkpoint["num_classes"] != NUM_CLASSES:
        raise ValueError("Expected a 21-class MobileNetV2 checkpoint")
    config = checkpoint["config"]
    set_seed(config["seed"])
    mapping, loaders = checked_loaders(dataset_root, config, device, workers)
    if checkpoint["label_mapping"] != mapping:
        raise ValueError("Checkpoint label mapping differs")

    model = build_mobilenetv2(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    weights = config.get("class_weights")
    weights = torch.tensor(weights, device=device) if weights is not None else None
    metrics = export_evaluation(
        model,
        loaders["test"],
        device,
        mapping,
        output_dir,
        criterion=nn.CrossEntropyLoss(weight=weights),
        measure_latency=measure_latency,
    )
    print("Test:", json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    train = commands.add_parser("train", help="train one configuration")
    evaluate = commands.add_parser("evaluate", help="evaluate the selected checkpoint")
    for command in (train, evaluate):
        command.add_argument("--dataset-root", required=True, type=Path)
        command.add_argument("--run-dir", required=True, type=Path)
        command.add_argument("--device", choices=("cuda", "cpu"),
                             default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--workers", default=2, type=int)

    train.add_argument("--batch-size", default=DEFAULTS["batch_size"], type=int)
    train.add_argument("--epochs", default=DEFAULTS["epochs"], type=int)
    train.add_argument("--lr", default=1e-4, type=float)
    train.add_argument("--patience", default=DEFAULTS["early_stopping_patience"], type=int)
    train.add_argument("--no-augmentation", dest="augmentation", action="store_false")
    train.add_argument("--class-weights", action="store_true")
    evaluate.add_argument("--measure-latency", action="store_true")

    arguments = vars(parser.parse_args())
    if arguments["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; enable a GPU runtime")
    if arguments["workers"] < 0:
        parser.error("--workers must be nonnegative")
    mode = arguments.pop("mode")
    if mode == "train":
        train_run(**arguments)
    else:
        evaluate_run(**arguments)


if __name__ == "__main__":
    main()
