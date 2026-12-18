"""Probe-set evaluation metrics (REPRODUCTION_SPEC §2.3 & §4.2)."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import equinox as eqx
import h5py as h5
import jax
import jax.numpy as jnp
import numpy as np


EVALUATOR_PRIMARY_METRIC = {
    "train_eval": "masked_acc",
    "icl": "masked_acc",
    "flip_icl": "masked_acc",
    "iwl_copy_avail": "masked_acc",
    "pure_iwl": "full_vocab_acc",
}

MASKED_EVALUATORS = ("train_eval", "icl", "flip_icl", "iwl_copy_avail")
_EPS = 1e-30


def build_or_load_probe_sets(
    eval_data: Dict[str, Dict[str, Any]],
    probe_size: int = 1024,
    seed: int = 0,
    save_path: Optional[Path] = None,
) -> Dict[str, Dict[str, jax.Array]]:
    """Draw fixed 1,024-item probe sets per evaluator once, or load if already saved."""
    if save_path is not None and Path(save_path).exists():
        loaded: Dict[str, Dict[str, jax.Array]] = {}
        with h5.File(save_path, "r") as f:
            for k in f.keys():
                loaded[k] = {
                    "examples": jnp.array(f[k]["examples"]),
                    "labels": jnp.array(f[k]["labels"]),
                }
        return loaded

    rng = np.random.default_rng(seed)
    probes: Dict[str, Dict[str, jax.Array]] = {}
    for k, v in eval_data.items():
        ex = np.asarray(v["examples"])
        lb = np.asarray(v["labels"])
        n = ex.shape[0]
        if n > probe_size:
            idx = np.sort(rng.choice(n, size=probe_size, replace=False))
            ex = ex[idx]
            lb = lb[idx]
        probes[k] = {"examples": jnp.array(ex), "labels": jnp.array(lb)}

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with h5.File(save_path, "w") as f:
            for k, v in probes.items():
                grp = f.create_group(k)
                grp.create_dataset("examples", data=np.asarray(v["examples"]))
                grp.create_dataset("labels", data=np.asarray(v["labels"]))
    return probes


def compute_masked_in_context_accuracy(
    logits: np.ndarray | jax.Array,
    labels_seq: np.ndarray | jax.Array,
) -> Tuple[np.ndarray, float]:
    """Compute masked in-context accuracy exactly as `coopetition_paper_plots.ipynb` / `main.py`.

    Labels absent from `labels_seq[:, :-1]` are masked to -1e20 before argmax.
    Returns (per_item_correct_bool, mean_accuracy).
    """
    z = np.asarray(logits, dtype=np.float32)
    y = np.asarray(labels_seq, dtype=np.int32)
    num_classes = z.shape[-1]
    ctx = y[:, :-1]
    target = y[:, -1]

    mask = np.zeros((z.shape[0], num_classes), dtype=bool)
    row_idx = np.arange(z.shape[0])[:, None]
    mask[row_idx, ctx] = True

    masked_z = np.where(mask, z, -1e20)
    preds = np.argmax(masked_z, axis=-1)
    correct = preds == target
    return correct, float(np.mean(correct))


def compute_full_vocab_accuracy(
    logits: np.ndarray | jax.Array,
    targets: np.ndarray | jax.Array,
) -> Tuple[np.ndarray, float]:
    """Full-vocabulary argmax accuracy over all classes."""
    z = np.asarray(logits, dtype=np.float32)
    y = np.asarray(targets, dtype=np.int32)
    correct = np.argmax(z, axis=-1) == y
    return correct, float(np.mean(correct))


def compute_softmax_collapse_fraction(logits: np.ndarray | jax.Array) -> float:
    """Pri25 SC fraction: share of items where sum(exp(z - max z)) == 1 in float32."""
    z = np.asarray(logits, dtype=np.float32)
    z_shifted = z - np.max(z, axis=-1, keepdims=True)
    exp_sum = np.sum(np.exp(z_shifted), axis=-1, dtype=np.float32)
    return float(np.mean(exp_sum == np.float32(1.0)))


def extract_flip_pair_labels(labels_seq: np.ndarray | jax.Array) -> Tuple[np.ndarray, np.ndarray]:
    """On `flip_icl` items, extract (y_ICL, y_CIWL).

    y_ICL = labels_seq[:, -1] (the distractor's label assigned by `fewshot_fliplabels`).
    y_CIWL = the other label present in context `labels_seq[:, :-1]` (query's trained label).
    """
    y = np.asarray(labels_seq, dtype=np.int32)
    y_icl = y[:, -1]
    ctx = y[:, :-1]
    diff_mask = ctx != y_icl[:, None]
    if not np.all(np.any(diff_mask, axis=1)):
        raise ValueError("flip_icl item missing distinct y_CIWL label in context")
    first_other = np.argmax(diff_mask, axis=1)
    y_ciwl = ctx[np.arange(y.shape[0]), first_other]
    return y_icl, y_ciwl


def compute_g_flip(
    logits: np.ndarray | jax.Array,
    labels_seq: np.ndarray | jax.Array,
) -> Dict[str, Any]:
    """Canonical G_flip = z(y_ICL) - z(y_CIWL) in float32 (REPRODUCTION_SPEC §4.2).

    Positive = ICL preferred.
    """
    z = np.asarray(logits, dtype=np.float32)
    y_icl, y_ciwl = extract_flip_pair_labels(labels_seq)
    rows = np.arange(z.shape[0])
    g_flip = (z[rows, y_icl] - z[rows, y_ciwl]).astype(np.float32)
    return {
        "values": g_flip,
        "mean": float(np.mean(g_flip)),
        "median": float(np.median(g_flip)),
        "p10": float(np.percentile(g_flip, 10)),
        "p90": float(np.percentile(g_flip, 90)),
        "frac_gt_0": float(np.mean(g_flip > 0.0)),
    }


def _compute_logit_stats(z: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Query logit statistics in float32."""
    z32 = np.asarray(z, dtype=np.float32)
    z_max = np.max(z32, axis=-1)
    # Top-2 values using partition
    top2 = np.partition(z32, -2, axis=-1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    correct_logit = z32[np.arange(z32.shape[0]), targets]
    vocab_std = np.std(z32, axis=-1)

    z_shifted = z32 - z_max[:, None]
    exp_z = np.exp(z_shifted)
    probs = exp_z / np.sum(exp_z, axis=-1, keepdims=True)
    log_probs = z_shifted - np.log(np.sum(exp_z, axis=-1, keepdims=True))
    ce_loss = -log_probs[np.arange(z32.shape[0]), targets]
    entropy = -np.sum(probs * log_probs, axis=-1)

    return {
        "ce_loss": float(np.mean(ce_loss)),
        "max_logit_mean": float(np.mean(z_max)),
        "max_logit_max": float(np.max(z_max)),
        "top1_top2_margin_mean": float(np.mean(margin)),
        "correct_logit_mean": float(np.mean(correct_logit)),
        "logit_std_mean": float(np.mean(vocab_std)),
        "softmax_entropy_mean": float(np.mean(entropy)),
        "sc_fraction": compute_softmax_collapse_fraction(z32),
    }


def _make_batched_aux_fn(fwd_fn):
    @eqx.filter_jit
    def _batch_forward(model, x, y, keys):
        aux = jax.vmap(partial(fwd_fn, model=model))(x=x, y=y, key=keys)
        logits = aux["out"][:, -1, :].astype(jnp.float32)
        block_outs = aux["transformer_output"]["block_outputs"]
        attn_scores = jnp.stack(
            [b["attn_output"]["attn_scores"][:, 0, :, -1, :] for b in block_outs],
            axis=1,
        ).astype(jnp.float32)
        attn_pre = jnp.stack(
            [b["attn_output"]["attn_pre_softmax"][:, 0, :, -1, :] for b in block_outs],
            axis=1,
        ).astype(jnp.float32)
        return logits, attn_scores, attn_pre

    return _batch_forward


def evaluate_probe_metrics(
    model: Any,
    fwd_fn: Any,
    probe_sets: Dict[str, Dict[str, jax.Array]],
    key: jax.Array,
    eval_batch_size: int = 256,
    batched_aux_fn: Any = None,
) -> Dict[str, Any]:
    """Compute all REPRODUCTION_SPEC §4.2 probe metrics across evaluators."""
    if batched_aux_fn is None:
        batched_aux_fn = _make_batched_aux_fn(fwd_fn)

    eval_seeds = jax.random.split(key, len(probe_sets))
    out: Dict[str, Any] = {"evaluators": {}, "params": {}}

    unembed_w = np.asarray(model.unembed.weight, dtype=np.float32)  # (C, d_model)
    unembed_row_norms = np.linalg.norm(unembed_w, axis=-1)

    ln_w = getattr(model.transformer.norm, "weight", None)
    ln_b = getattr(model.transformer.norm, "bias", None)
    out["params"]["final_ln_weight_norm"] = (
        float(np.linalg.norm(np.asarray(ln_w, dtype=np.float32))) if ln_w is not None else 0.0
    )
    out["params"]["final_ln_bias_norm"] = (
        float(np.linalg.norm(np.asarray(ln_b, dtype=np.float32))) if ln_b is not None else 0.0
    )
    out["params"]["unembed_row_norm_all_mean"] = float(np.mean(unembed_row_norms))

    for ev_seed, (ev_name, ev_data) in zip(eval_seeds, probe_sets.items()):
        x_all = ev_data["examples"]
        y_all = ev_data["labels"]
        total = int(x_all.shape[0])

        logits_chunks: List[np.ndarray] = []
        attn_scores_chunks: List[np.ndarray] = []
        attn_pre_chunks: List[np.ndarray] = []
        sub_seed = ev_seed
        for start in range(0, total, eval_batch_size):
            end = min(start + eval_batch_size, total)
            sub_seed, batch_seed = jax.random.split(sub_seed)
            item_keys = jax.random.split(batch_seed, end - start)
            lg, asc, apr = batched_aux_fn(model, x_all[start:end], y_all[start:end], item_keys)
            logits_chunks.append(np.asarray(lg, dtype=np.float32))
            attn_scores_chunks.append(np.asarray(asc, dtype=np.float32))
            attn_pre_chunks.append(np.asarray(apr, dtype=np.float32))

        logits = np.concatenate(logits_chunks, axis=0)
        attn_scores = np.concatenate(attn_scores_chunks, axis=0)  # (N, L, H, S)
        attn_pre = np.concatenate(attn_pre_chunks, axis=0)        # (N, L, H, S)
        y_np = np.asarray(y_all, dtype=np.int32)

        ev_metrics: Dict[str, Any] = _compute_logit_stats(logits, y_np[:, -1])
        _, full_acc = compute_full_vocab_accuracy(logits, y_np[:, -1])
        ev_metrics["full_vocab_acc"] = full_acc

        # pure_iwl reports full-vocabulary accuracy ONLY (REPRODUCTION_SPEC §2.3)
        if ev_name != "pure_iwl":
            _, masked_acc = compute_masked_in_context_accuracy(logits, y_np)
            ev_metrics["masked_acc"] = masked_acc

        if ev_name == "flip_icl":
            g_flip = compute_g_flip(logits, y_np)
            ev_metrics["g_flip_mean"] = g_flip["mean"]
            ev_metrics["g_flip_median"] = g_flip["median"]
            ev_metrics["g_flip_p10"] = g_flip["p10"]
            ev_metrics["g_flip_p90"] = g_flip["p90"]
            ev_metrics["g_flip_frac_gt_0"] = g_flip["frac_gt_0"]

        # Attention metrics per layer & head
        p_attn = np.clip(attn_scores, _EPS, 1.0)
        attn_ent = -np.sum(attn_scores * np.log(p_attn), axis=-1)  # (N, L, H)
        ev_metrics["attn_query_entropy_mean"] = np.mean(attn_ent, axis=0).astype(np.float32)  # (L, H)
        pre_max_per_item = np.max(attn_pre, axis=-1)  # (N, L, H)
        ev_metrics["attn_pre_softmax_max_mean"] = np.mean(pre_max_per_item, axis=0).astype(np.float32)
        ev_metrics["attn_pre_softmax_max_global"] = np.max(pre_max_per_item, axis=0).astype(np.float32)

        # Present vs absent unembed row norms
        ctx_labels = y_np[:, :-1]
        present_unique = np.unique(ctx_labels)
        present_mask = np.zeros(unembed_row_norms.shape[0], dtype=bool)
        present_mask[present_unique] = True
        absent_mask = ~present_mask
        # Per-item mean present norm, plus batch-absent mean norm
        ev_metrics["unembed_row_norm_present_mean"] = float(
            np.mean(unembed_row_norms[ctx_labels])
        )
        ev_metrics["unembed_row_norm_absent_mean"] = (
            float(np.mean(unembed_row_norms[absent_mask])) if np.any(absent_mask) else 0.0
        )

        out["evaluators"][ev_name] = ev_metrics

    return out
