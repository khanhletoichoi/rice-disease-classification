"""Read stored benchmark and selective-evaluation results (no dependencies)."""
import json
import math
from pathlib import Path


def read_latency(root, run_paths):
    """Return only benchmark records whose model and run match displayed results."""
    try:
        data = json.loads((Path(root) / "comparison" / "latency_cpu.json").read_text(encoding="utf-8"))
        if data["scope"] != "model_forward_only" or data["device"] != "cpu":
            return [], {}
        rows = []
        for path in run_paths:
            path = Path(path)
            record = data["models"].get(path.parent.name, {})
            if record.get("run") != path.name:
                continue
            value = float(record["median_ms"])
            if math.isfinite(value) and value >= 0:
                rows.append({"model": path.parent.name, "run": path.name, "median_ms": value})
        metadata = {key: data.get(key) for key in
                    ("platform", "torch_version", "torch_threads", "batch_size", "warmup_per_repeat",
                     "images_per_repeat", "repeats")}
        return rows, metadata
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return [], {}


def read_selective(run_path, config, test_metrics):
    """Accept only an evaluation matching the run model, epoch, dataset and Test size."""
    path = Path(run_path)
    try:
        protocol = json.loads((path / "selective" / "protocol.json").read_text(encoding="utf-8"))
        results = json.loads((path / "selective" / "metrics.json").read_text(encoding="utf-8"))
        validation = json.loads((path / "validation_metrics.json").read_text(encoding="utf-8"))
        if (
            protocol["model_name"] != path.parent.name
            or protocol["best_epoch"] != validation["best_epoch"]
            or protocol["dataset_revision"] != config["dataset_revision"]
            or not .50 <= float(protocol["selected_threshold"]) <= .95
        ):
            return None
        test = results["test"]
        rows = []
        for policy in ("baseline", "quality_only", "quality_confidence"):
            row = test[policy]
            if row["total"] != test_metrics["num_samples"]:
                return None
            count = row["accepted"]
            if row["total"] <= 0 or not 0 <= count <= row["total"] or row["rejected"] != row["total"] - count:
                return None
            if not 0 <= row["wrong_accepted"] <= count:
                return None
            elapsed = float(row["estimated_mean_ms"])
            if not math.isfinite(elapsed) or elapsed < 0:
                return None
            if not math.isclose(float(row["coverage"]), count / row["total"], abs_tol=1e-9):
                return None
            for key in ("coverage", "rejection_rate", "wrong_per_all", "wrong_per_accepted",
                        "macro_f1_accepted", "accuracy_accepted"):
                value = row[key]
                if value is None and not count and key in ("wrong_per_accepted", "macro_f1_accepted", "accuracy_accepted"):
                    continue
                if not 0 <= float(value) <= 1:
                    return None
            rows.append({"policy": policy, **row})
        return protocol, rows
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
