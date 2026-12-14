"""Compare local trained checkpoints in one reproducible CPU forward benchmark."""

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import mean, median

import torch

from src.dataset import IMAGE_SIZE, NUM_CLASSES, load_label_mapping
from src.evaluate import benchmark_inference, save_json
from src.models.cnn import BaselineCNN
from src.models.mobilenetv2 import build_mobilenetv2
from src.models.resnet18 import build_resnet18

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "cnn": "baseline",
    "resnet18": "finetune-20261210T162516405498Z",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "results/comparison/latency_cpu.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    mapping = load_label_mapping(ROOT / "config/label_mapping.json")
    selected_mobile = json.loads(
        (ROOT / "results/mobilenetv2/summary.json").read_text(encoding="utf-8")
    )["selected_configuration"]
    runs = {**RUNS, "mobilenetv2": selected_mobile}
    builders = {
        "cnn": BaselineCNN,
        "resnet18": lambda: build_resnet18(pretrained=False),
        "mobilenetv2": lambda: build_mobilenetv2(pretrained=False),
    }

    sample_count, warmup, repeats, seed = 100, 20, 3, 42
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand((sample_count, 3, IMAGE_SIZE, IMAGE_SIZE), generator=generator)
    labels = torch.zeros(10, dtype=torch.long)
    batches = [(batch, labels) for batch in inputs.split(10)]
    models, measurements, missing = {}, {}, {}
    for name, run in runs.items():
        path = args.checkpoints / name / "best_model.pth"
        if not path.is_file():
            missing[name] = {"run": run, "reason": "checkpoint_missing"}
            continue
        validation = json.loads(
            (ROOT / "results" / name / run / "validation_metrics.json").read_text(encoding="utf-8")
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["model_name"] != name or checkpoint["num_classes"] != NUM_CLASSES
                or checkpoint["label_mapping"] != mapping
                or checkpoint["best_epoch"] != validation["best_epoch"]
                or not math.isclose(checkpoint["validation_metrics"]["macro_f1"], validation["macro_f1"])):
            raise ValueError(f"Checkpoint does not match the selected run {name}/{run}: {path}")
        model = builders[name]()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models[name] = model
        measurements[name] = []
        del checkpoint

    if not models:
        raise FileNotFoundError("No selected checkpoints found.")

    names = list(models)
    for repeat in range(repeats):
        # Rotate the first model to reduce systematic ordering effects.
        first = repeat % len(names)
        for name in names[first:] + names[:first]:
            measurements[name].append(
                benchmark_inference(models[name], batches, "cpu", warmup, sample_count)
            )

    results = {
        name: {
            "run": runs[name],
            "median_ms": median(item["median_ms"] for item in rows),
            "mean_ms": mean(item["mean_ms"] for item in rows),
            "repeat_medians_ms": [item["median_ms"] for item in rows],
        }
        for name, rows in measurements.items()
    }
    output = {
        "scope": "model_forward_only",
        "device": "cpu",
        "platform": f"{platform.system()} {platform.machine()}",
        "processor": platform.processor(),
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "batch_size": 1,
        "dtype": str(inputs.dtype),
        "input": f"seeded_uniform_rgb_3x{IMAGE_SIZE}x{IMAGE_SIZE}",
        "seed": seed,
        "warmup_per_repeat": warmup,
        "images_per_repeat": sample_count,
        "repeats": repeats,
        "models": results,
        "missing": missing,
    }
    save_json(output, args.output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
