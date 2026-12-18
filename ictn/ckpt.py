"""Checkpoint save/load/resume helpers matching upstream Equinox serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import equinox as eqx
import jax


def ckpt_filename(iteration: int) -> str:
    """Upstream zero-padded 11-digit checkpoint filename."""
    return f"{int(iteration):011d}.eqx"


def save_checkpoint(
    ckpt_dir: str | Path,
    iteration: int,
    model: Any,
    opt_state: Any,
    eval_model_seed: jax.Array,
    train_data_seed: jax.Array,
    train_model_seed: jax.Array,
) -> Path:
    """Serialize checkpoint in exact upstream format (`iter`, `seeds`, `opt_state`, `model`)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / ckpt_filename(iteration)
    ckpt = {
        "iter": int(iteration),
        "seeds": {
            "eval_model_seed": eval_model_seed,
            "train_data_seed": train_data_seed,
            "train_model_seed": train_model_seed,
        },
        "opt_state": opt_state,
        "model": model,
    }
    eqx.tree_serialise_leaves(str(path), ckpt)
    return path


def load_checkpoint(
    ckpt_path: str | Path,
    model_template: Any,
    opt_state_template: Any,
    eval_model_seed_template: jax.Array,
    train_data_seed_template: jax.Array,
    train_model_seed_template: jax.Array,
) -> Dict[str, Any]:
    """Deserialize an upstream-compatible checkpoint."""
    ckpt_fmt = {
        "iter": -1,
        "seeds": {
            "eval_model_seed": eval_model_seed_template,
            "train_data_seed": train_data_seed_template,
            "train_model_seed": train_model_seed_template,
        },
        "opt_state": opt_state_template,
        "model": model_template,
    }
    return eqx.tree_deserialise_leaves(str(ckpt_path), ckpt_fmt)


def find_latest_checkpoint(ckpt_dir: str | Path) -> Optional[Path]:
    """Return the highest-iteration `.eqx` checkpoint in `ckpt_dir`, or None."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None
    ckpts = sorted(ckpt_dir.glob("*.eqx"))
    return ckpts[-1] if ckpts else None
