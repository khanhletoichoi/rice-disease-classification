"""Shared training loop: model selection uses validation Macro-F1 only."""
import random
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from .dataset import NUM_CLASSES
from .evaluate import evaluate_model, save_json
from matplotlib.figure import Figure


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_class_weights(train_dataset, num_classes=NUM_CLASSES):
    """Inverse-frequency weights computed on Train only."""
    counts = torch.bincount(torch.tensor(train_dataset.targets, dtype=torch.long),
                           minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError(f"Training dataset must contain all {num_classes} classes")
    return counts.sum().float() / (num_classes * counts.float())


def _train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    loss_sum, denominator_sum, correct, total = 0.0, 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        if logits.shape != (labels.shape[0], NUM_CLASSES):
            raise ValueError("Expected model output [B, 21]")
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        weight = criterion.weight
        denominator = labels.numel() if weight is None else weight[labels].sum().item()
        loss_sum += loss.item() * denominator
        denominator_sum += denominator
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    if not total:
        raise ValueError("Empty training loader")
    return loss_sum / denominator_sum, correct / total


def _save_curves(history, output_dir):
    frame = pd.DataFrame(history)
    for key, ylabel in [("loss", "Loss"), ("accuracy", "Accuracy")]:
        fig = Figure(figsize=(7, 4))
        ax = fig.subplots()
        ax.plot(frame["epoch"], frame[f"train_{key}"], label="Train")
        ax.plot(frame["epoch"], frame[f"val_{key}"], label="Validation")
        ax.set(xlabel="Epoch", ylabel=ylabel, title=f"{ylabel} curve")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / f"{key}_curve.png", dpi=200)
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(frame["epoch"], frame["val_macro_f1"], label="Validation Macro-F1")
    ax.set(xlabel="Epoch", ylabel="Macro-F1", title="Validation Macro-F1")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "macro_f1_curve.png", dpi=200)


def fit(model, loaders, optimizer, criterion, device, *, model_name,
        output_dir, checkpoint_dir, config, label_mapping, epochs=15, patience=4,
        scheduler=None, report_epoch_time=False):
    """Train using Train/Validation only, restore best weights, return history and best metrics.

    Move model to device before creating optimizer. Config must describe actual
    model construction, preprocessing, seed and experiment hyperparameters.
    CrossEntropyLoss must use reduction='mean'.
    Enable report_epoch_time to estimate the remaining time after epoch one.
    """
    if not isinstance(criterion, nn.CrossEntropyLoss) or criterion.reduction != "mean":
        raise ValueError("Use CrossEntropyLoss(reduction='mean')")
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    if len(label_mapping) != NUM_CLASSES or set(label_mapping.values()) != set(range(NUM_CLASSES)):
        raise ValueError("Invalid label mapping")
    if any(k not in config for k in ("seed", "image_size", "mean", "std", "augmentation")):
        raise ValueError("config must record seed, image_size, mean, std and augmentation")
    output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best_model.pth"
    device = torch.device(device)
    model.to(device)
    criterion.to(device)
    config = {**config, "model_name": model_name, "num_classes": NUM_CLASSES,
              "epochs": epochs, "early_stopping_patience": patience,
              "optimizer": optimizer.__class__.__name__,
              "learning_rates": [g["lr"] for g in optimizer.param_groups],
              "loss_function": criterion.__class__.__name__,
              "class_weights": criterion.weight.detach().cpu().tolist() if criterion.weight is not None else None,
              "torch_version": str(torch.__version__), "device": str(device),
              "dependencies": {name: version(name) for name in (
                  "torch", "torchvision", "numpy", "pandas", "matplotlib", "scikit-learn", "Pillow"
              )},
              "selection_metric": "macro_f1"}
    save_json(config, output_dir / "config.json")
    history, best_metrics = [], None
    best_f1, stale = -1.0, 0
    first_epoch_start = perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _train_epoch(model, loaders["train"], optimizer, criterion, device)
        val, _, _ = evaluate_model(model, loaders["validation"], device, criterion)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                        "val_macro_f1": val["macro_f1"], "val_macro_precision": val["macro_precision"],
                        "val_macro_recall": val["macro_recall"], "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(f"Epoch {epoch:02d}/{epochs} | Train loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"Val loss={val['loss']:.4f} acc={val['accuracy']:.4f} F1={val['macro_f1']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1, stale = val["macro_f1"], 0
            best_metrics = {**val, "best_epoch": epoch}
            torch.save({"model_name": model_name, "num_classes": NUM_CLASSES,
                        "model_state_dict": model.state_dict(), "config": config,
                        "label_mapping": label_mapping, "best_epoch": epoch,
                        "validation_metrics": best_metrics}, checkpoint_path)
            save_json(best_metrics, output_dir / "validation_metrics.json")
        else:
            stale += 1
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val["loss"])
            else:
                scheduler.step()
        if report_epoch_time and epoch == 1:
            elapsed = perf_counter() - first_epoch_start
            remaining = elapsed * (epochs - 1)
            print(f"First epoch: {elapsed:.1f}s | "
                  f"Estimated remaining at the same pace: {remaining / 60:.1f} min")
        if stale >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    _save_curves(history, output_dir)
    return pd.DataFrame(history), best_metrics
