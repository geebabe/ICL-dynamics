"""Upstream argparse configuration builders and environment reporting."""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ictn.compat import ACTIVE_SHIMS, apply_compat_shims
from ictn.schedules import build_production_schedules


def _get_version(pkg: str) -> Optional[str]:
    try:
        mod = importlib.import_module(pkg)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return None


def collect_env_report(write_path: Optional[Path] = None) -> Dict[str, Any]:
    """Collect environment versions, device kind, XLA flags, and active shims."""
    apply_compat_shims()
    import jax

    devices = [
        {
            "id": int(d.id),
            "platform": str(d.platform),
            "device_kind": str(getattr(d, "device_kind", d.platform)),
        }
        for d in jax.devices()
    ]
    report: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            "jax": _get_version("jax"),
            "jaxlib": _get_version("jaxlib"),
            "equinox": _get_version("equinox"),
            "optax": _get_version("optax"),
            "numpy": _get_version("numpy"),
            "h5py": _get_version("h5py"),
            "scipy": _get_version("scipy"),
            "torch": _get_version("torch"),
            "torchvision": _get_version("torchvision"),
        },
        "default_backend": str(jax.default_backend()),
        "devices": devices,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "active_shims": list(ACTIVE_SHIMS),
    }
    if write_path is not None:
        write_path = Path(write_path)
        write_path.parent.mkdir(parents=True, exist_ok=True)
        write_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _parse_upstream_args(argv: List[str]):
    apply_compat_shims()
    import main_utils
    import opto

    parser = main_utils.create_parser()
    opto.add_args_to_parser(parser)
    return parser.parse_args(argv)


def build_default_eval_opts(
    norotate_h5: str | Path,
    base_folder: str | Path,
    run_name: str = "default_eval",
    eval_iters: int = 5000,
    eval_bs: int = 1000,
):
    """Exact flags from upstream `coopetition_paper_sweep.py` section 'MAKE EVAL DATA'."""
    argv = [
        "--raw_name",
        "--base_folder", str(base_folder),
        "--run", run_name,
        "--suppress_output",
        "--data_type", "file",
        "--data_file", str(norotate_h5),
        "--pos_embedding_type", "ape",
        "--depth", "2",
        "--d_model", "64",
        "--num_heads", "8",
        "--init_seed", "5",
        "--train_seed", "2",
        "--mixing_coeffs", "1.0",
        "--pt_burstiness", "1",
        "--train_context_len", "2",
        "--fs_relabel", "0",
        "--class_split", "1600", "0", "23",
        "--exemplar_split", "5", "0", "15",
        "--train_iters", "101",
        "--eval_every", "50",
        "--eval_iters", str(eval_iters),
        "--eval_bs", str(eval_bs),
        "--lr", "0.00001",
        "--optimizer", "adam",
        "--pe_names", "train_eval", "iwl_copy_avail", "flip_icl", "icl", "pure_iwl",
        "--pe_classes", "train", "train", "train", "train", "train",
        "--pe_exemplars", "train", "train", "train", "train", "train",
        "--pe_burstiness", "1", "0", "1", "1", "0",
        "--pe_fs_relabel_scheme", "None", "None", "flip", "01", "None",
        "--pe_no_support", "0", "1", "0", "0", "1",
        "--pe_unique_rest", "0", "1", "0", "0", "1",
        "--pe_assign_query_label_random", "0", "1", "0", "0", "0",
        "--save_eval_data", "eval_data.h5",
    ]
    return _parse_upstream_args(argv)


def build_main_opts(
    reordered_h5: str | Path,
    eval_data_h5: str | Path,
    base_folder: str | Path,
    run_name: str,
    init_seed: int = 5,
    train_seed: int = 2,
    train_iters: int = 20_000_000,
    eval_sched: Optional[List[int]] = None,
    ckpt_sched: Optional[List[int]] = None,
    eval_bs: int = 1000,
    suppress_output: bool = True,
):
    """Build upstream main config (REPRODUCTION_SPEC §2.1–2.2)."""
    if init_seed not in (5, 6, 7):
        raise ValueError(f"Expected init_seed in (5, 6, 7), got {init_seed}")
    if eval_sched is None or ckpt_sched is None:
        default_e, default_c = build_production_schedules(train_iters=train_iters)
        eval_sched = eval_sched if eval_sched is not None else default_e
        ckpt_sched = ckpt_sched if ckpt_sched is not None else default_c

    argv = [
        "--raw_name",
        "--base_folder", str(base_folder),
        "--run", run_name,
        "--data_type", "file",
        "--data_file", str(reordered_h5),
        "--pos_embedding_type", "ape",
        "--depth", "2",
        "--d_model", "64",
        "--num_heads", "8",
        "--init_seed", str(init_seed),
        "--train_seed", str(train_seed),
        "--mixing_coeffs", "1.0",
        "--pt_burstiness", "1",
        "--train_context_len", "2",
        "--fs_relabel", "0",
        "--class_split", "12800", "0", "184",
        "--exemplar_split", "20", "0", "0",
        "--train_iters", str(train_iters),
        "--train_bs", "32",
        "--eval_bs", str(eval_bs),
        "--eval_sched", *[str(x) for x in eval_sched],
        "--ckpt_sched", *[str(x) for x in ckpt_sched],
        "--lr", "0.00001",
        "--optimizer", "adam",
        "--weight_decay", "0.0",
        "--load_eval_data", str(eval_data_h5),
    ]
    if suppress_output:
        argv.append("--suppress_output")
    return _parse_upstream_args(argv)


def build_mq_opts(**kwargs):
    """Positive control: match_query_and_distractors = True (REPRODUCTION_SPEC §3 R5)."""
    opts = build_main_opts(**kwargs)
    opts.match_query_and_distractors = True
    return opts


def build_ciwl_only_opts(**kwargs):
    """CIWL-only data configuration matching upstream `coopetition_paper_sweep.py`."""
    opts = build_main_opts(**kwargs)
    opts.assign_query_label_random = True
    opts.pt_burstiness = [0]
    opts.pt_no_support = [1]
    opts.pt_unique_rest = [1]
    return opts


def build_file_smoke_opts(
    base_folder: str | Path,
    data_file: str | Path,
    run_name: str = "smoke_file",
    class_split: Tuple[int, int, int] = (64, 0, 0),
    exemplar_split: Tuple[int, int, int] = (5, 0, 0),
    train_iters: int = 101,
    eval_every: int = 50,
    eval_iters: int = 64,
    eval_bs: int = 32,
    init_seed: int = 5,
    train_seed: int = 2,
    eval_seed: int = 1,
    eval_sched: Optional[List[int]] = None,
    ckpt_sched: Optional[List[int]] = None,
    suppress_output: bool = True,
):
    """Fast CPU-friendly `--data_type file` configuration exercising production model path."""
    argv = [
        "--raw_name",
        "--base_folder", str(base_folder),
        "--run", run_name,
        "--data_type", "file",
        "--data_file", str(data_file),
        "--pos_embedding_type", "ape",
        "--depth", "2",
        "--d_model", "64",
        "--num_heads", "8",
        "--init_seed", str(init_seed),
        "--train_seed", str(train_seed),
        "--eval_seed", str(eval_seed),
        "--mixing_coeffs", "1.0",
        "--pt_burstiness", "1",
        "--train_context_len", "2",
        "--fs_relabel", "0",
        "--class_split", str(class_split[0]), str(class_split[1]), str(class_split[2]),
        "--exemplar_split", str(exemplar_split[0]), str(exemplar_split[1]), str(exemplar_split[2]),
        "--train_iters", str(train_iters),
        "--train_bs", "32",
        "--eval_iters", str(eval_iters),
        "--eval_bs", str(eval_bs),
        "--lr", "0.00001",
        "--optimizer", "adam",
        "--weight_decay", "0.0",
        "--pe_names", "train_eval", "iwl_copy_avail", "flip_icl", "icl", "pure_iwl",
        "--pe_classes", "train", "train", "train", "train", "train",
        "--pe_exemplars", "train", "train", "train", "train", "train",
        "--pe_burstiness", "1", "0", "1", "1", "0",
        "--pe_fs_relabel_scheme", "None", "None", "flip", "01", "None",
        "--pe_no_support", "0", "1", "0", "0", "1",
        "--pe_unique_rest", "0", "1", "0", "0", "1",
        "--pe_assign_query_label_random", "0", "1", "0", "0", "0",
    ]
    if eval_sched is not None:
        argv.extend(["--eval_sched", *[str(x) for x in eval_sched]])
    else:
        argv.extend(["--eval_every", str(eval_every)])
    if ckpt_sched is not None:
        argv.extend(["--ckpt_sched", *[str(x) for x in ckpt_sched]])
    if suppress_output:
        argv.append("--suppress_output")
    return _parse_upstream_args(argv)


def build_onehot_smoke_opts(
    base_folder: str | Path,
    run_name: str = "smoke_onehot",
    num_classes: int = 32,
    train_iters: int = 101,
    eval_every: int = 50,
    eval_iters: int = 64,
    eval_bs: int = 32,
    init_seed: int = 5,
    train_seed: int = 2,
    eval_seed: int = 1,
    eval_sched: Optional[List[int]] = None,
    ckpt_sched: Optional[List[int]] = None,
    suppress_output: bool = True,
):
    """Fast CPU-friendly onehot configuration mirroring upstream smoke test."""
    argv = [
        "--raw_name",
        "--base_folder", str(base_folder),
        "--run", run_name,
        "--data_type", "onehot",
        "--pos_embedding_type", "ape",
        "--depth", "2",
        "--d_model", "64",
        "--num_heads", "8",
        "--init_seed", str(init_seed),
        "--train_seed", str(train_seed),
        "--eval_seed", str(eval_seed),
        "--mixing_coeffs", "1.0",
        "--pt_burstiness", "1",
        "--train_context_len", "2",
        "--fs_relabel", "0",
        "--class_split", str(num_classes), "0", "0",
        "--exemplar_split", "1", "0", "0",
        "--train_iters", str(train_iters),
        "--train_bs", "32",
        "--eval_iters", str(eval_iters),
        "--eval_bs", str(eval_bs),
        "--lr", "0.00001",
        "--optimizer", "adam",
        "--weight_decay", "0.0",
        "--pe_names", "train_eval", "iwl_copy_avail", "flip_icl", "icl", "pure_iwl",
        "--pe_classes", "train", "train", "train", "train", "train",
        "--pe_exemplars", "train", "train", "train", "train", "train",
        "--pe_burstiness", "1", "0", "1", "1", "0",
        "--pe_fs_relabel_scheme", "None", "None", "flip", "01", "None",
        "--pe_no_support", "0", "1", "0", "0", "1",
        "--pe_unique_rest", "0", "1", "0", "0", "1",
        "--pe_assign_query_label_random", "0", "1", "0", "0", "0",
    ]
    if eval_sched is not None:
        argv.extend(["--eval_sched", *[str(x) for x in eval_sched]])
    else:
        argv.extend(["--eval_every", str(eval_every)])
    if ckpt_sched is not None:
        argv.extend(["--ckpt_sched", *[str(x) for x in ckpt_sched]])
    if suppress_output:
        argv.append("--suppress_output")
    return _parse_upstream_args(argv)
