"""Evaluate the RiceCare quality/confidence gates using fixed Validation and Test splits.

Run python -m app.evaluate_selective --help. This does not train or tune a model.
"""
import argparse
import csv
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 21
THRESHOLDS = tuple(x / 100 for x in range(50, 96, 5))
SPLIT_COUNTS = {"validation": 2858, "test": 2850}
DATASET_REVISION = "c8ed15d1572a5bdcd6368cb5aa6e2b0de36a44c3"


@dataclass(frozen=True)
class Observation:
    true_id: int
    predicted_id: int
    confidence: float
    quality_passed: bool
    decode_ms: float = 0.0
    quality_ms: float = 0.0
    inference_ms: float = 0.0


def summarize(rows, policy, threshold=None):
    """Macro-F1 uses all 21 labels (zero for absent classes); None if no accepted rows."""
    if not rows:
        raise ValueError("Cannot evaluate an empty split")
    if policy not in {"baseline", "quality_only", "quality_confidence"}:
        raise ValueError("Unknown policy")
    if policy == "quality_confidence" and (
        threshold is None or not math.isfinite(threshold) or not 0 <= threshold <= 1
    ):
        raise ValueError("A valid confidence threshold is required")
    accepted = []
    times = []
    for row in rows:
        quality_ok = policy == "baseline" or row.quality_passed
        keep = quality_ok and (
            policy != "quality_confidence" or row.confidence >= threshold
        )
        if keep:
            accepted.append(row)
        times.append(row.decode_ms + (row.quality_ms if policy != "baseline" else 0.0)
                     + (row.inference_ms if quality_ok else 0.0))
    total, count = len(rows), len(accepted)
    wrong = sum(r.true_id != r.predicted_id for r in accepted)
    f1 = []
    for label in range(NUM_CLASSES):
        tp = sum(r.true_id == label and r.predicted_id == label for r in accepted)
        fp = sum(r.true_id != label and r.predicted_id == label for r in accepted)
        fn = sum(r.true_id == label and r.predicted_id != label for r in accepted)
        denom = 2 * tp + fp + fn
        f1.append(2 * tp / denom if denom else 0.0)
    return {
        "total": total, "accepted": count, "rejected": total - count,
        "coverage": count / total, "rejection_rate": (total - count) / total,
        "wrong_accepted": wrong, "wrong_per_all": wrong / total,
        "wrong_per_accepted": wrong / count if count else None,
        "accuracy_accepted": (count - wrong) / count if count else None,
        "macro_f1_accepted": mean(f1) if count else None,
        "true_classes_accepted": len({r.true_id for r in accepted}),
        "estimated_mean_ms": mean(times), "estimated_median_ms": median(times),
    }


def select_threshold(validation, min_quality_coverage=0.90):
    """Choose only on validation; retain >=90% of quality-passed images by default."""
    if not 0 < min_quality_coverage <= 1:
        raise ValueError("Minimum coverage must be in (0, 1]")
    eligible = sum(row.quality_passed for row in validation)
    if not eligible:
        raise ValueError("No validation images passed quality screening")
    scores = []
    for threshold in THRESHOLDS:
        metrics = summarize(validation, "quality_confidence", threshold)
        conditional_coverage = metrics["accepted"] / eligible
        scores.append({"threshold": threshold, "coverage_among_quality_passed": conditional_coverage,
                       **metrics})
    candidates = [s for s in scores if s["coverage_among_quality_passed"] >= min_quality_coverage
                  and s["macro_f1_accepted"] is not None]
    if not candidates:
        raise ValueError("No candidate met minimum Validation coverage; do not tune on Test")
    best = max(candidates, key=lambda s: (s["macro_f1_accepted"], s["coverage"], -s["threshold"]))
    return best["threshold"], scores


def list_images(dataset, split):
    """Match RiceDataset: numeric folders, .jpg files, known split counts."""
    images = []
    for label in range(NUM_CLASSES):
        folder = dataset / split / str(label)
        files = sorted(folder.glob("*.jpg"))
        if not files:
            raise ValueError(f"Missing JPEGs: {folder}")
        images.extend((file, label) for file in files if file.is_file())
    if len(images) != SPLIT_COUNTS[split]:
        raise ValueError(f"{split}: expected {SPLIT_COUNTS[split]} images, found {len(images)}")
    return images


def collect(images, predictor, mapping):
    from app.quality import assess, decode_image

    rows = []
    for i, (path, label_id) in enumerate(images, 1):
        # The processed dataset must be valid. Fail instead of silently skipping rows.
        start = perf_counter()
        image = decode_image(path.read_bytes())
        decode_ms = (perf_counter() - start) * 1000
        if image.size != (224, 224):
            raise ValueError(f"Expected processed 224x224 image: {path}")
        start = perf_counter()
        quality = assess(image)
        quality_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        result = predictor(image)
        infer_ms = (perf_counter() - start) * 1000
        rows.append(Observation(label_id, mapping[result["label"]], float(result["confidence"]),
                                quality["passed"], decode_ms, quality_ms, infer_ms))
        if i % 250 == 0 or i == len(images):
            print(f"  {i}/{len(images)}", flush=True)
    return rows


def run(args):
    import torch
    from PIL import Image
    from app.checkpoint import sha256
    from app.predictor import load_predictor
    from src.dataset import load_label_mapping

    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    mapping = load_label_mapping(ROOT / "config/label_mapping.json")
    if load_label_mapping(args.dataset / "label_mapping.json") != mapping:
        raise ValueError("Dataset label mapping does not match the repository")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    validation_files = list_images(args.dataset, "validation")
    predictor = load_predictor(args.checkpoint, device="cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["config"].get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Checkpoint dataset revision does not match the project")
    metadata = {
        "dataset_revision": DATASET_REVISION,
        "model_name": predictor.model_name,
        "best_epoch": checkpoint.get("best_epoch"),
        "checkpoint_sha256": sha256(args.checkpoint),
        "threshold_candidates": list(THRESHOLDS),
        "min_coverage_among_quality_passed_validation": args.min_quality_coverage,
        "selection_rule": "max validation macro_f1_accepted, then coverage, then lower threshold",
        "device": "cpu", "torch_version": str(torch.__version__), "threads": args.threads,
        "platform": platform.platform(), "warmup": 10,
        "latency_scope": "estimated sum of measured read/decode, quality and inference stages; excludes UI and Grad-CAM",
        "quality_scope": "processed 224x224 JPEGs; does not measure real-world capture or OOD performance",
    }
    del checkpoint
    # Warm up with a synthetic image; do not inspect Test for selection.
    for _ in range(10):
        predictor(Image.new("RGB", (224, 224), "gray"))
    print("Validation:", flush=True)
    validation = collect(validation_files, predictor, mapping)
    threshold, sweep = select_threshold(validation, args.min_quality_coverage)
    metadata["selected_threshold"] = threshold
    # Only now enumerate and evaluate Test; never choose a threshold from its labels.
    print(f"Selected threshold on Validation: {threshold:.0%}\nTest:", flush=True)
    test = collect(list_images(args.dataset, "test"), predictor, mapping)
    policies = ("baseline", "quality_only", "quality_confidence")
    results = {split: {policy: summarize(rows, policy, threshold) for policy in policies}
               for split, rows in (("validation", validation), ("test", test))}
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, data in (("protocol.json", metadata), ("metrics.json", results)):
        (args.output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
    with (args.output / "validation_thresholds.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Saved: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="processed_dataset root")
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted best_model.pth")
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--min-quality-coverage", type=float, default=0.90)
    parser.add_argument("--threads", type=int, default=1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
