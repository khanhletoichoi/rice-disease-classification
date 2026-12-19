"""Discover the existing labeled demo images without loading a model."""
import re
from pathlib import Path


def discover_samples(root, mapping):
    """Return {label_id: Path}; ignore unexpected names, reject duplicate IDs."""
    valid_ids = set(mapping.values())
    samples = {}
    root = Path(root)
    for path in sorted(root.glob("*/*.jpg")):
        if not path.is_file():
            continue
        match = re.fullmatch(r"(\d{2})_01\.jpg", path.name)
        if not match:
            continue
        label_id = int(match.group(1))
        if label_id not in valid_ids or not path.parent.name.startswith(f"{label_id:02d}-"):
            continue
        if label_id in samples:
            raise ValueError(f"Duplicate demo sample for class {label_id}")
        samples[label_id] = path
    return samples
