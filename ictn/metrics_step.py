"""Per-step parameter/gradient/update instrumentation (REPRODUCTION_SPEC §4.1).

Computes norms, gradient alignment rho_g = cos(W, -g), realized update alignment
rho_Delta = cos(W, Delta), radial step r = <W, Delta>/||W||, and second-order term
||Delta - (<Delta, W>/||W||^2) W||^2 / (2||W||) inside the jitted step, with
on-device accumulation across eval windows [e_k, e_{k+1}).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ictn.verify_upstream import format_key_path

_EPS = 1e-30
METRIC_FIELDS = ("norm_w", "norm_g", "norm_d", "rho_g", "rho_d", "r", "second_order")


def project_orthogonal(vec: jax.Array, ref: jax.Array, eps: float = _EPS) -> jax.Array:
    """Pure helper returning the component of `vec` orthogonal to `ref`."""
    v = vec.astype(jnp.float32)
    r = ref.astype(jnp.float32)
    r_sq = jnp.sum(r * r)
    dot = jnp.sum(v * r)
    coeff = jnp.where(r_sq > eps, dot / jnp.maximum(r_sq, eps), 0.0)
    return v - coeff * r


def _leaf_metrics(w: jax.Array, g: jax.Array, d: jax.Array) -> jax.Array:
    """Compute the 7 scalar metrics for one tensor (w, g, d) as float32[7]."""
    wf = w.astype(jnp.float32)
    gf = g.astype(jnp.float32)
    df = d.astype(jnp.float32)

    norm_w = jnp.sqrt(jnp.sum(wf * wf))
    norm_g = jnp.sqrt(jnp.sum(gf * gf))
    norm_d = jnp.sqrt(jnp.sum(df * df))

    dot_w_neg_g = jnp.sum(wf * (-gf))
    dot_w_d = jnp.sum(wf * df)

    rho_g = jnp.where(
        (norm_w > _EPS) & (norm_g > _EPS),
        dot_w_neg_g / jnp.maximum(norm_w * norm_g, _EPS),
        0.0,
    )
    rho_d = jnp.where(
        (norm_w > _EPS) & (norm_d > _EPS),
        dot_w_d / jnp.maximum(norm_w * norm_d, _EPS),
        0.0,
    )
    r = jnp.where(norm_w > _EPS, dot_w_d / jnp.maximum(norm_w, _EPS), 0.0)

    d_perp = project_orthogonal(df, wf)
    d_perp_sq = jnp.sum(d_perp * d_perp)
    second_order = jnp.where(
        norm_w > _EPS,
        d_perp_sq / jnp.maximum(2.0 * norm_w, _EPS),
        0.0,
    )

    return jnp.stack([norm_w, norm_g, norm_d, rho_g, rho_d, r, second_order])


def get_tracked_leaf_names(model: eqx.Module) -> List[str]:
    """Return ordered names of all tracked arrays (all array leaves + Q/K/V slices + global)."""
    arrays = eqx.filter(model, eqx.is_array)
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(arrays)
    names: List[str] = []
    for key_path, arr in leaves_with_path:
        path = format_key_path(key_path)
        names.append(path)
        if path.endswith(".attn.qkv.weight") and arr.ndim == 2 and arr.shape[0] % 3 == 0:
            names.extend([f"{path}.Q", f"{path}.K", f"{path}.V"])
    names.append("__global__")
    return names


def get_tracked_leaf_dims(model: eqx.Module) -> List[int]:
    """Return parameter counts matching `get_tracked_leaf_names(model)` for 3/sqrt(n) null bands."""
    arrays = eqx.filter(model, eqx.is_array)
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(arrays)
    dims: List[int] = []
    total = 0
    for key_path, arr in leaves_with_path:
        path = format_key_path(key_path)
        n = int(arr.size)
        dims.append(n)
        total += n
        if path.endswith(".attn.qkv.weight") and arr.ndim == 2 and arr.shape[0] % 3 == 0:
            slice_n = n // 3
            dims.extend([slice_n, slice_n, slice_n])
    dims.append(total)
    return dims


def compute_step_metrics_matrix(
    w_before: eqx.Module,
    grad: eqx.Module,
    w_after: eqx.Module,
) -> jax.Array:
    """Compute float32[num_tracked, 7] metrics for leaves, Q/K/V slices, and __global__."""
    arr_before = eqx.filter(w_before, eqx.is_array)
    arr_grad = eqx.filter(grad, eqx.is_array)
    arr_after = eqx.filter(w_after, eqx.is_array)

    before_leaves, _ = jax.tree_util.tree_flatten_with_path(arr_before)
    grad_leaves, _ = jax.tree_util.tree_flatten(arr_grad)
    after_leaves, _ = jax.tree_util.tree_flatten(arr_after)

    rows: List[jax.Array] = []
    sum_w_sq = jnp.array(0.0, dtype=jnp.float32)
    sum_g_sq = jnp.array(0.0, dtype=jnp.float32)
    sum_d_sq = jnp.array(0.0, dtype=jnp.float32)
    sum_w_neg_g = jnp.array(0.0, dtype=jnp.float32)
    sum_w_d = jnp.array(0.0, dtype=jnp.float32)

    deltas: List[Tuple[jax.Array, jax.Array]] = []

    for (key_path, w), g, w_next in zip(before_leaves, grad_leaves, after_leaves):
        wf = w.astype(jnp.float32)
        gf = g.astype(jnp.float32)
        df = (w_next - w).astype(jnp.float32)
        deltas.append((wf, df))

        rows.append(_leaf_metrics(wf, gf, df))

        sum_w_sq = sum_w_sq + jnp.sum(wf * wf)
        sum_g_sq = sum_g_sq + jnp.sum(gf * gf)
        sum_d_sq = sum_d_sq + jnp.sum(df * df)
        sum_w_neg_g = sum_w_neg_g + jnp.sum(wf * (-gf))
        sum_w_d = sum_w_d + jnp.sum(wf * df)

        path = format_key_path(key_path)
        if path.endswith(".attn.qkv.weight") and wf.ndim == 2 and wf.shape[0] % 3 == 0:
            chunk = wf.shape[0] // 3
            for s_idx in range(3):
                sl = slice(s_idx * chunk, (s_idx + 1) * chunk)
                rows.append(_leaf_metrics(wf[sl], gf[sl], df[sl]))

    norm_w_g = jnp.sqrt(sum_w_sq)
    norm_g_g = jnp.sqrt(sum_g_sq)
    norm_d_g = jnp.sqrt(sum_d_sq)

    rho_g_g = jnp.where(
        (norm_w_g > _EPS) & (norm_g_g > _EPS),
        sum_w_neg_g / jnp.maximum(norm_w_g * norm_g_g, _EPS),
        0.0,
    )
    rho_d_g = jnp.where(
        (norm_w_g > _EPS) & (norm_d_g > _EPS),
        sum_w_d / jnp.maximum(norm_w_g * norm_d_g, _EPS),
        0.0,
    )
    r_g = jnp.where(norm_w_g > _EPS, sum_w_d / jnp.maximum(norm_w_g, _EPS), 0.0)

    coeff = jnp.where(sum_w_sq > _EPS, sum_w_d / jnp.maximum(sum_w_sq, _EPS), 0.0)
    d_perp_sq_g = jnp.array(0.0, dtype=jnp.float32)
    for wf, df in deltas:
        dp = df - coeff * wf
        d_perp_sq_g = d_perp_sq_g + jnp.sum(dp * dp)
    second_order_g = jnp.where(
        norm_w_g > _EPS,
        d_perp_sq_g / jnp.maximum(2.0 * norm_w_g, _EPS),
        0.0,
    )
    rows.append(
        jnp.stack([norm_w_g, norm_g_g, norm_d_g, rho_g_g, rho_d_g, r_g, second_order_g])
    )
    return jnp.stack(rows, axis=0)


def init_step_accumulator(num_tracked: int) -> Dict[str, jax.Array]:
    """Create an on-device accumulator for window means."""
    return {
        "sum_matrix": jnp.zeros((num_tracked, len(METRIC_FIELDS)), dtype=jnp.float32),
        "count": jnp.array(0, dtype=jnp.int32),
    }


def update_step_accumulator(
    acc: Dict[str, jax.Array],
    step_matrix: jax.Array,
) -> Dict[str, jax.Array]:
    """Update on-device accumulator inside jitted train_step."""
    return {
        "sum_matrix": acc["sum_matrix"] + step_matrix,
        "count": acc["count"] + jnp.array(1, dtype=jnp.int32),
    }


def flush_step_accumulator(acc: Dict[str, jax.Array]) -> Tuple[np.ndarray, int, Dict[str, jax.Array]]:
    """Flush on-device accumulator to host numpy array of means and reset."""
    count = int(np.asarray(acc["count"]))
    sum_mat = np.asarray(acc["sum_matrix"], dtype=np.float32)
    mean_mat = sum_mat / max(count, 1)
    new_acc = init_step_accumulator(sum_mat.shape[0])
    return mean_mat, count, new_acc
