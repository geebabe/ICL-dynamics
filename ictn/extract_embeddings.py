"""Wrapper reproducing upstream `omni_features_extract.py` with configurable paths.

Imports `OmniglotFull`, `RotateAndFlipTransform`, and `RotateAndFlipDataset`
directly from upstream `omniglot_dataset.py` without modifying or copying it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional

import h5py
import numpy as np

from ictn.compat import apply_compat_shims
from ictn.data_manifest import build_and_verify_manifest
from ictn.paths import get_paths


def extract_omniglot_embeddings(
    data_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    batch_size: int = 2048,
    num_examples: int = 20,
    keep_all_h5: bool = False,
) -> Dict[str, Any]:
    """Run upstream ResNet-18 feature extraction and build reordered/norotate HDF5 files."""
    apply_compat_shims()
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms
    from torchvision.models import ResNet18_Weights, resnet18
    from tqdm import tqdm

    from omniglot_dataset import (
        OmniglotFull,
        RotateAndFlipDataset,
        RotateAndFlipTransform,
    )

    paths = get_paths()
    data_dir = Path(data_dir) if data_dir is not None else paths.data_dir
    output_dir = Path(output_dir) if output_dir is not None else paths.embeddings_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    t0 = perf_counter()

    data_transforms = {
        224: transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    }

    rotate_and_flip_transform = RotateAndFlipTransform()
    input_datasets = {
        t: RotateAndFlipDataset(
            OmniglotFull(root=str(data_dir), transform=data_transforms[t]),
            transform=rotate_and_flip_transform,
        )
        for t in data_transforms
    }

    rnet18 = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if torch.cuda.is_available():
        rnet18 = rnet18.to("cuda")
    fc_layer = rnet18.fc
    rnet18.fc = nn.Identity()
    rnet18.eval()
    models_dict = {"resnet18": [rnet18, fc_layer]}

    results: Dict[str, Any] = {}
    for m in models_dict:
        results[m] = {}
        for t in input_datasets:
            results[m][t] = {i: {"feat": [], "last": []} for i in range(num_examples)}

    with torch.no_grad():
        for t, ds in input_datasets.items():
            for i in range(num_examples):
                loader = DataLoader(
                    Subset(ds, np.arange(i, len(ds), 20)),
                    batch_size=batch_size,
                )
                for b, _ in tqdm(loader, desc=f"ex {i}/{num_examples - 1}"):
                    if torch.cuda.is_available():
                        b = b.to("cuda")
                    for m in models_dict:
                        feat = models_dict[m][0](b)
                        results[m][t][i]["feat"].append(feat.to("cpu"))
                        results[m][t][i]["last"].append(models_dict[m][1](feat).to("cpu"))

    all_h5_path = output_dir / "omniglot_features_all.h5"
    reordered_path = output_dir / "omniglot_features_reordered.h5"
    norotate_path = output_dir / "omniglot_features_norotate.h5"

    with h5py.File(all_h5_path, "w") as f:
        for m in results:
            for t in results[m]:
                feat_list, last_list = [], []
                for i in results[m][t]:
                    feat_list.append(np.concatenate(results[m][t][i]["feat"]))
                    last_list.append(np.concatenate(results[m][t][i]["last"]))
                f.create_dataset(f"{m}/{t}/feat", data=np.stack(feat_list, axis=1))
                f.create_dataset(f"{m}/{t}/last", data=np.stack(last_list, axis=1))

        train_class_inds = (np.arange(1600)[None, :] + (1623 * np.arange(8))[:, None]).reshape(-1)
        test_class_inds = (np.arange(1600, 1623)[None, :] + (1623 * np.arange(8))[:, None]).reshape(-1)

        with h5py.File(reordered_path, "w") as reordered:
            def _reorder(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    reordered.create_dataset(
                        name,
                        data=np.concatenate([obj[train_class_inds], obj[test_class_inds]], axis=0),
                    )
            f.visititems(_reorder)

        with h5py.File(norotate_path, "w") as norotate:
            def _norotate(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    norotate.create_dataset(name, data=obj[:1623])
            f.visititems(_norotate)

    wall_clock_s = perf_counter() - t0
    extraction_meta = {
        "device": device,
        "device_name": device_name,
        "batch_size": batch_size,
        "num_examples": num_examples,
        "wall_clock_s": float(wall_clock_s),
    }

    manifest = build_and_verify_manifest(
        reordered_h5=reordered_path,
        norotate_h5=norotate_path,
        output_path=output_dir / "data_manifest.json",
        all_h5=all_h5_path,
        extraction_meta=extraction_meta,
    )

    if not keep_all_h5 and all_h5_path.exists():
        all_h5_path.unlink()

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--keep_all_h5", action="store_true")
    args = parser.parse_args()
    manifest = extract_omniglot_embeddings(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        keep_all_h5=args.keep_all_h5,
    )
    print("Extraction complete. Wall-clock (s):", manifest["extraction"]["wall_clock_s"])


if __name__ == "__main__":
    main()
