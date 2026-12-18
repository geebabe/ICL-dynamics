"""Data manifest, SHA-256 verification, and embedding sanity statistics (G0.3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import h5py as h5
import numpy as np

EXPECTED_REORDERED_SHAPE = (12984, 20, 512)
EXPECTED_NOROTATE_SHAPE = (1623, 20, 512)


def compute_sha256(file_path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_within_between_cosine(
    features: np.ndarray,
    num_classes_sample: int = 500,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute mean within-class and between-class cosine similarity on random classes.

    Args:
        features: array of shape (num_classes, num_exemplars, dim)
        num_classes_sample: number of random classes to sample (default 500)
        seed: RNG seed
    """
    if features.ndim != 3:
        raise ValueError(f"Expected 3D array (C, E, D), got {features.shape}")
    n_classes, n_ex, _ = features.shape
    if n_ex < 2 or n_classes < 2:
        raise ValueError(f"Need >= 2 classes and >= 2 exemplars, got {features.shape}")

    rng = np.random.default_rng(seed)
    k = min(num_classes_sample, n_classes)
    cls_idx = np.sort(rng.choice(n_classes, size=k, replace=False))
    sub = np.asarray(features[cls_idx], dtype=np.float64)

    norms = np.linalg.norm(sub, axis=-1, keepdims=True)
    x_norm = sub / np.maximum(norms, 1e-12)

    # Sum of normalized vectors per class: (k, D), and global sum: (D,)
    s_c = np.sum(x_norm, axis=1)
    s_all = np.sum(s_c, axis=0)

    # Within-class off-diagonal pairs: sum_c (||s_c||^2 - n_ex)
    within_sum = float(np.sum(s_c * s_c) - k * n_ex)
    within_count = k * n_ex * (n_ex - 1)
    within_mean = within_sum / within_count

    # Between-class pairs: ||s_all||^2 - sum_c ||s_c||^2
    between_sum = float(np.sum(s_all * s_all) - np.sum(s_c * s_c))
    between_count = k * (k - 1) * n_ex * n_ex
    between_mean = between_sum / between_count

    return {
        "sampled_classes": int(k),
        "within_class_cosine_mean": float(within_mean),
        "between_class_cosine_mean": float(between_mean),
        "within_gt_between": bool(within_mean > between_mean),
    }


def inspect_embedding_h5(
    h5_path: str | Path,
    dataset_key: str = "resnet18/224/feat",
    num_classes_sample: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Inspect an Omniglot embedding HDF5 file and compute manifest stats."""
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing HDF5 file: {path}")

    sha256 = compute_sha256(path)
    size_bytes = path.stat().st_size

    datasets_info: Dict[str, Any] = {}
    with h5.File(path, "r") as f:
        def _visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5.Dataset):
                arr = np.asarray(obj)
                datasets_info[name] = {
                    "shape": [int(s) for s in arr.shape],
                    "dtype": str(arr.dtype),
                    "nan_count": int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0,
                    "inf_count": int(np.isinf(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0,
                }
        f.visititems(_visit)
        if dataset_key not in f:
            raise KeyError(f"Dataset '{dataset_key}' not found in {path}")
        feat = np.asarray(f[dataset_key])

    cosine_stats = compute_within_between_cosine(
        feat, num_classes_sample=num_classes_sample, seed=seed
    )

    return {
        "path": str(path),
        "size_bytes": int(size_bytes),
        "sha256": sha256,
        "primary_dataset": dataset_key,
        "datasets": datasets_info,
        "cosine_stats": cosine_stats,
    }


def build_and_verify_manifest(
    reordered_h5: str | Path,
    norotate_h5: str | Path,
    output_path: Optional[Path] = None,
    all_h5: Optional[str | Path] = None,
    extraction_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate manifest for G0.3 and assert all acceptance checks."""
    reordered = inspect_embedding_h5(reordered_h5)
    norotate = inspect_embedding_h5(norotate_h5)

    r_feat = reordered["datasets"]["resnet18/224/feat"]
    n_feat = norotate["datasets"]["resnet18/224/feat"]

    assert tuple(r_feat["shape"]) == EXPECTED_REORDERED_SHAPE, (
        f"Expected reordered shape {EXPECTED_REORDERED_SHAPE}, got {r_feat['shape']}"
    )
    assert tuple(n_feat["shape"]) == EXPECTED_NOROTATE_SHAPE, (
        f"Expected norotate shape {EXPECTED_NOROTATE_SHAPE}, got {n_feat['shape']}"
    )
    assert r_feat["nan_count"] == 0 and r_feat["inf_count"] == 0, "NaN/Inf in reordered feat"
    assert n_feat["nan_count"] == 0 and n_feat["inf_count"] == 0, "NaN/Inf in norotate feat"
    assert reordered["cosine_stats"]["within_gt_between"], "reordered within <= between cosine"
    assert norotate["cosine_stats"]["within_gt_between"], "norotate within <= between cosine"

    manifest: Dict[str, Any] = {
        "reordered": reordered,
        "norotate": norotate,
        "g0_3_pass": True,
    }
    if all_h5 is not None and Path(all_h5).exists():
        manifest["all_h5_sha256"] = compute_sha256(all_h5)
        manifest["all_h5_size_bytes"] = int(Path(all_h5).stat().st_size)
    if extraction_meta is not None:
        manifest["extraction"] = extraction_meta

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2) + "\n")

    return manifest
