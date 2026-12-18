"""Runtime compatibility shims for upstream `aadityasingh/icl-dynamics`.

Upstream targets JAX 0.4.26 and uses deprecated/removed aliases (`jax.tree_map`,
`jax.tree_leaves`, `eqx.static_field`) depending on installed JAX/Equinox versions.
Shims are applied ONLY when an expected attribute is missing, and every applied
shim is recorded in `ACTIVE_SHIMS`. Upstream files are never modified.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

ACTIVE_SHIMS: List[Dict[str, str]] = []
_APPLIED = False


def ensure_upstream_on_path(upstream_dir: Path | None = None) -> Path:
    """Add `upstream/icl-dynamics` to `sys.path` if not already present."""
    if upstream_dir is None:
        upstream_dir = Path(__file__).resolve().parent.parent / "upstream" / "icl-dynamics"
    resolved = upstream_dir.resolve()
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    return resolved


def apply_compat_shims(upstream_dir: Path | None = None) -> List[Dict[str, str]]:
    """Apply minimal runtime compatibility shims before importing upstream modules.

    Returns a list of dicts describing shims that were actually applied.
    """
    global _APPLIED
    ensure_upstream_on_path(upstream_dir)

    if _APPLIED:
        return list(ACTIVE_SHIMS)

    import jax
    import jax.tree_util as jtu
    import equinox as eqx
    import numpy as np

    if not hasattr(np, "bool8"):
        np.bool8 = np.bool_  # type: ignore[attr-defined]
        ACTIVE_SHIMS.append({
            "target": "numpy.bool8",
            "replacement": "numpy.bool_",
            "reason": "Removed in NumPy 2.0; required by nptyping==2.0.1",
        })

    if not hasattr(jax, "tree_map"):
        jax.tree_map = jtu.tree_map  # type: ignore[attr-defined]
        ACTIVE_SHIMS.append({
            "target": "jax.tree_map",
            "replacement": "jax.tree_util.tree_map",
            "reason": "Removed in newer JAX; used by upstream main.py and models.py",
        })

    if not hasattr(jax, "tree_leaves"):
        jax.tree_leaves = jtu.tree_leaves  # type: ignore[attr-defined]
        ACTIVE_SHIMS.append({
            "target": "jax.tree_leaves",
            "replacement": "jax.tree_util.tree_leaves",
            "reason": "Removed in newer JAX; used by upstream main.py",
        })

    if not hasattr(eqx, "static_field"):
        eqx.static_field = lambda **kwargs: eqx.field(static=True, **kwargs)  # type: ignore[attr-defined]
        ACTIVE_SHIMS.append({
            "target": "eqx.static_field",
            "replacement": "eqx.field(static=True)",
            "reason": "Removed/deprecated in newer Equinox; used by upstream models.py",
        })

    _APPLIED = True
    return list(ACTIVE_SHIMS)
