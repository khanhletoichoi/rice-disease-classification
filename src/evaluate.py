"""Shared evaluation and reporting for the 21-class rice dataset."""
import json
from itertools import chain
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from .dataset import NUM_CLASSES


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@torch.inference_mode()
def evaluate_model(model, loader, device, criterion=None):
    """Return (metrics, true_ids, predicted_ids), without modifying weights."""
    model.eval()
    y_true, y_pred = [], []
    total_loss, loss_denominator = 0.0, 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if logits.shape != (labels.shape[0], NUM_CLASSES):
            raise ValueError("Expected model output [B, 21]")
        if criterion is not None:
            # Correct epoch averaging for the mean CrossEntropyLoss, including weights.
            weight = getattr(criterion, "weight", None)
            denominator = labels.numel() if weight is None else weight[labels].sum().item()
            total_loss += criterion(logits, labels).item() * denominator
            loss_denominator += denominator
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    if not y_true:
        raise ValueError("Empty evaluation loader")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0
    )
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)),
               "macro_precision": float(precision), "macro_recall": float(recall),
               "macro_f1": float(f1), "num_samples": len(y_true)}
    if criterion is not None:
        metrics["loss"] = total_loss / loss_denominator
    return metrics, y_true, y_pred


@torch.inference_mode()
def benchmark_inference(model, loader, device, warmup=10, max_images=100):
    """Batch-1 forward latency, excluding decoding, transfer and preprocessing."""
    device = torch.device(device)
    if warmup < 0 or max_images < 1:
        raise ValueError("warmup must be nonnegative and max_images must be positive")
    model.eval()
    sample_batches = iter(loader)
    first_batch = next(sample_batches, None)
    if first_batch is None:
        raise ValueError("Empty inference loader")
    images, _ = first_batch
    x = images[:1].to(device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        model(x)
    sync()
    durations = []
    for images, _ in chain((first_batch,), sample_batches):
        inputs = images.to(device)
        for i in range(len(inputs)):
            image = inputs[i:i+1]
            sync()
            start = time.perf_counter()
            model(image)
            sync()
            durations.append((time.perf_counter() - start) * 1000)
            if len(durations) >= max_images:
                break
        if len(durations) >= max_images:
            break
    return {"mean_ms": float(np.mean(durations)), "median_ms": float(np.median(durations)),
            "num_images": len(durations), "batch_size": 1, "warmup": warmup,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "scope": "model_forward_only"}


def export_evaluation(model, loader, device, label_mapping, output_dir,
                      split="test", criterion=None, measure_latency=False):
    """Call on Test only after selecting the best checkpoint using Validation."""
    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test")
    if len(label_mapping) != NUM_CLASSES or set(label_mapping.values()) != set(range(NUM_CLASSES)):
        raise ValueError("Expected the shared 21-class label_mapping.json")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ids = list(range(NUM_CLASSES))
    names = [name for name, _ in sorted(label_mapping.items(), key=lambda item: item[1])]
    metrics, y_true, y_pred = evaluate_model(model, loader, device, criterion)
    if measure_latency:
        metrics["inference_latency"] = benchmark_inference(model, loader, device)
    save_json(metrics, output_dir / f"{split}_metrics.json")
    report = classification_report(y_true, y_pred, labels=ids, target_names=names,
                                   output_dict=True, zero_division=0)
    prefix = "" if split == "test" else "validation_"
    pd.DataFrame(report).T.to_csv(output_dir / f"{prefix}classification_report.csv", encoding="utf-8-sig")
    matrix = confusion_matrix(y_true, y_pred, labels=ids)
    pd.DataFrame(matrix, index=names, columns=names).to_csv(
        output_dir / f"{prefix}confusion_matrix.csv", encoding="utf-8-sig")
    fig = Figure(figsize=(10, 9))
    ax = fig.subplots()
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=ids, yticks=ids, xlabel="Predicted class ID", ylabel="True class ID",
           title=f"{split.title()} confusion matrix")
    ax.set_xticklabels(ids, rotation=45)
    ax.set_yticklabels(ids)
    for i in ids:
        for j in ids:
            if matrix[i, j]:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}confusion_matrix.png", dpi=200)
    return metrics
