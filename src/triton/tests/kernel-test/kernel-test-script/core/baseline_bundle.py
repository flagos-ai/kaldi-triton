"""Bundle serialization helpers for kernel baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_bundle(output_dir: str | Path, metadata: dict, tensors: dict) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(out / "tensors.npz", **tensors)


def load_bundle(bundle_dir: str | Path) -> tuple[dict, dict]:
    root = Path(bundle_dir)
    metadata_path = root / "metadata.json"
    tensors_path = root / "tensors.npz"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    if not tensors_path.exists():
        raise FileNotFoundError(f"Missing tensors bundle: {tensors_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(tensors_path, allow_pickle=False) as data:
        tensors = {key: data[key] for key in data.files}
    return metadata, tensors

