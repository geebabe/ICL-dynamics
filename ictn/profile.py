"""Step 8 GPU/CPU profiling protocol and budget projection (G0.7).

Safety factor of 1.2 is applied EXACTLY ONCE:
  raw_gpu_h = (compile_s + (N/32)*t_step_s + |E|*t_eval_s + |C|*t_ckpt_s + load_s) / 3600
  projected_gpu_h = raw_gpu_h * 1.2
Pilot eligibility (Step 9): projected_gpu_h <= 3.0 (never multiply by 1.2 again).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional

import jax
import numpy as np

from ictn.ckpt import save_checkpoint
from ictn.compat import apply_compat_shims
from ictn.metrics_eval import (
    _make_batched_aux_fn,
    build_or_load_probe_sets,
    evaluate_probe_metrics,
)
from ictn.metrics_step import (
    init_step_accumulator,
    get_tracked_leaf_names,
)
from ictn.schedules import build_production_schedules
from ictn.train_loop import make_train_step_fn

SAFETY_FACTOR = 1.2
PILOT_MAX_PROJECTED_GPU_H = 3.0
PHASE0_HARD_CAP_GPU_H = 8.0


@dataclass(frozen=True)
class ProfileMeasurement:
    """Measured per-component timings for one configuration."""

    device_kind: str
    deterministic_ops: bool
    instrument: bool
    compile_s: float
    step_median_ms: float
    step_p90_ms: float
    eval_s: float
    ckpt_s: float
    load_s: float
    warmup_steps: int
    measured_steps: int


def compute_gpu_projection(
    meas: ProfileMeasurement,
    n_sequences: int,
    train_bs: int = 32,
) -> Dict[str, Any]:
    """Compute raw and 1.2x-safe projected GPU-h for `n_sequences` with production E & C."""
    e_sched, c_sched = build_production_schedules(
        train_iters=n_sequences, train_bs=train_bs
    )
    n_steps = n_sequences // train_bs
    step_s = meas.step_median_ms / 1000.0
    raw_seconds = (
        meas.compile_s
        + n_steps * step_s
        + len(e_sched) * meas.eval_s
        + len(c_sched) * meas.ckpt_s
        + meas.load_s
    )
    raw_gpu_h = raw_seconds / 3600.0
    projected_gpu_h = raw_gpu_h * SAFETY_FACTOR
    return {
        "n_sequences": int(n_sequences),
        "n_steps": int(n_steps),
        "eval_count": len(e_sched),
        "ckpt_count": len(c_sched),
        "raw_gpu_h": float(raw_gpu_h),
        "safety_factor": SAFETY_FACTOR,
        "projected_gpu_h": float(projected_gpu_h),
        "pilot_eligible": bool(projected_gpu_h <= PILOT_MAX_PROJECTED_GPU_H),
    }


def _block_tree(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def run_profile_benchmark(
    opts,
    *,
    warmup_steps: int = 500,
    measure_steps: int = 20_000,
    instrument: bool = True,
    deterministic_ops: bool = False,
    ckpt_dir: Optional[Path] = None,
    data_copy_src: Optional[Path] = None,
    data_copy_dst: Optional[Path] = None,
) -> ProfileMeasurement:
    """Measure compile, step median/p90, eval, ckpt, and load times with block_until_ready."""
    import copy
    import shutil
    import tempfile
    from functools import partial
    import h5py as h5

    apply_compat_shims()
    import equinox as eqx
    import main as upstream_main
    import main_utils
    import opto
    import samplers

    opts = copy.deepcopy(opts)
    if opts.train_microbs is None:
        opts.train_microbs = opts.train_bs
    if opts.model_output_classes is None:
        opts.model_output_classes = opts.fs_relabel if opts.fs_relabel > 0 else opts.class_split[0]

    # 1. Measure data load/copy time
    t_load0 = perf_counter()
    if data_copy_src is not None and data_copy_dst is not None:
        data_copy_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(data_copy_src, data_copy_dst)
    data = main_utils.get_data_from_opts(opts)
    _block_tree(data)
    load_s = perf_counter() - t_load0

    splits = main_utils.get_splits_from_opts(opts, data.shape)
    zipf_ranks = jnp.arange(1, opts.class_split[0] + 1, dtype=jnp.float32)
    zipf_probs = 1 / zipf_ranks ** opts.zipf_alpha
    train_class_distr = zipf_probs / jnp.sum(zipf_probs)

    train_samplers = [
        partial(
            samplers.get_constant_burst_seq_idxs,
            classes=splits["class"]["train"],
            class_distr=train_class_distr,
            num_seqs=opts.train_bs,
            context_len=opts.train_context_len,
            burstiness=opts.pt_burstiness[i],
            distractor=upstream_main.smart_index(opts.pt_distract, i, 1),
            no_support=upstream_main.smart_index(opts.pt_no_support, i, 0),
            unique_rest=upstream_main.smart_index(opts.pt_unique_rest, i, 0),
        )
        for i in range(len(opts.mixing_coeffs))
    ]
    train_data_sampler = jax.jit(
        partial(
            samplers.make_data_sampler(
                partial(
                    samplers.get_mixed_seq_idxs,
                    mix_probabilities=jnp.array(opts.mixing_coeffs),
                    mix_substrate_fns=train_samplers,
                ),
                partial(
                    samplers.get_exemplar_inds,
                    allowed_inds=splits["exemplar"]["train"],
                    match_query_and_distractors=opts.match_query_and_distractors,
                ),
                fs_relabel=splits["relabeling"]["train"],
                noise_scale=opts.noise_scale_train,
                assign_query_label_random=opts.assign_query_label_random,
            ),
            data=data,
        )
    )

    model = main_utils.get_model_from_opts(opts, input_shape=(data.shape[-1],))
    optimizer = main_utils.get_optimizer_from_opts(opts)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    fwd_fn = opto.make_fn_from_opts(opts)
    step_fn = make_train_step_fn(instrument=instrument)
    acc = init_step_accumulator(len(get_tracked_leaf_names(model))) if instrument else None

    train_seed = jax.random.PRNGKey(opts.train_seed)
    eval_seed = jax.random.PRNGKey(opts.eval_seed)
    train_data_seed, train_model_seed = jax.random.split(train_seed)

    # 2. Measure JIT compile time (first step)
    train_data_seed, dkey = jax.random.split(train_data_seed)
    train_model_seed, mkey = jax.random.split(train_model_seed)
    batch = _block_tree(train_data_sampler(dkey))
    t_comp0 = perf_counter()
    _, model, opt_state, acc, step_mat = step_fn(
        model, fwd_fn, optimizer, opt_state, opts.train_microbs, opts.weight_decay,
        batch["examples"], batch["labels"], mkey, acc,
    )
    _block_tree((model, opt_state, acc, step_mat))
    compile_s = perf_counter() - t_comp0

    # 3. Warm-up + timed steps
    for _ in range(warmup_steps):
        train_data_seed, dkey = jax.random.split(train_data_seed)
        train_model_seed, mkey = jax.random.split(train_model_seed)
        batch = train_data_sampler(dkey)
        _, model, opt_state, acc, step_mat = step_fn(
            model, fwd_fn, optimizer, opt_state, opts.train_microbs, opts.weight_decay,
            batch["examples"], batch["labels"], mkey, acc,
        )
    _block_tree((model, opt_state, acc))

    step_times_ms = np.empty(measure_steps, dtype=np.float64)
    for idx in range(measure_steps):
        train_data_seed, dkey = jax.random.split(train_data_seed)
        train_model_seed, mkey = jax.random.split(train_model_seed)
        t0 = perf_counter()
        batch = train_data_sampler(dkey)
        _, model, opt_state, acc, step_mat = step_fn(
            model, fwd_fn, optimizer, opt_state, opts.train_microbs, opts.weight_decay,
            batch["examples"], batch["labels"], mkey, acc,
        )
        _block_tree((model, opt_state, acc))
        step_times_ms[idx] = (perf_counter() - t0) * 1000.0

    # 4. Measure eval point time (if eval data loaded/configured)
    eval_data: Dict[str, Dict[str, jax.Array]] = {}
    if opts.load_eval_data is not None:
        for eval_file in opts.load_eval_data:
            with h5.File(eval_file, "r") as ef:
                for k in ef:
                    eval_data[k] = {
                        "examples": jnp.array(ef[f"{k}/examples"]),
                        "labels": jnp.array(ef[f"{k}/labels"]),
                    }
    if eval_data:
        probe_sets = build_or_load_probe_sets(eval_data, probe_size=1024, seed=0)
        aux_fn = _make_batched_aux_fn(fwd_fn)
        # Warmup eval
        _ = evaluate_probe_metrics(model, fwd_fn, probe_sets, eval_seed, batched_aux_fn=aux_fn)
        t_ev0 = perf_counter()
        _ = upstream_main.evaluate(model, fwd_fn, eval_seed, eval_data, opts.eval_bs)
        if instrument:
            _ = evaluate_probe_metrics(model, fwd_fn, probe_sets, eval_seed, batched_aux_fn=aux_fn)
        eval_s = perf_counter() - t_ev0
    else:
        eval_s = 0.0

    # 5. Measure checkpoint write time
    tmp_ctx = tempfile.TemporaryDirectory() if ckpt_dir is None else None
    target_ckpt_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(ckpt_dir)
    t_ck0 = perf_counter()
    save_checkpoint(
        target_ckpt_dir, 0, model, opt_state, eval_seed, train_data_seed, train_model_seed
    )
    ckpt_s = perf_counter() - t_ck0
    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    device_kind = str(getattr(jax.devices()[0], "device_kind", jax.default_backend()))
    return ProfileMeasurement(
        device_kind=device_kind,
        deterministic_ops=bool(deterministic_ops),
        instrument=bool(instrument),
        compile_s=float(compile_s),
        step_median_ms=float(np.median(step_times_ms)),
        step_p90_ms=float(np.percentile(step_times_ms, 90)),
        eval_s=float(eval_s),
        ckpt_s=float(ckpt_s),
        load_s=float(load_s),
        warmup_steps=int(warmup_steps),
        measured_steps=int(measure_steps),
    )


def write_profile_outputs(
    measurements: List[ProfileMeasurement],
    csv_path: Path,
    report_path: Path,
) -> Dict[str, Any]:
    """Write `throughput.csv` and `profile_report.md` from measured ProfileMeasurements."""
    csv_path = Path(csv_path)
    report_path = Path(report_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for m in measurements:
        p20 = compute_gpu_projection(m, 20_000_000)
        p64 = compute_gpu_projection(m, 64_000_000)
        rows.append({
            "device_kind": m.device_kind,
            "deterministic_ops": m.deterministic_ops,
            "instrument": m.instrument,
            "compile_s": round(m.compile_s, 4),
            "step_median_ms": round(m.step_median_ms, 4),
            "step_p90_ms": round(m.step_p90_ms, 4),
            "eval_s": round(m.eval_s, 4),
            "ckpt_s": round(m.ckpt_s, 4),
            "load_s": round(m.load_s, 4),
            "raw_gpu_h_20m": round(p20["raw_gpu_h"], 4),
            "projected_gpu_h_20m": round(p20["projected_gpu_h"], 4),
            "pilot_eligible_20m": p20["pilot_eligible"],
            "raw_gpu_h_64m": round(p64["raw_gpu_h"], 4),
            "projected_gpu_h_64m": round(p64["projected_gpu_h"], 4),
        })

    fieldnames = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Phase 0 Profiling Report (G0.7)",
        "",
        "Formula (1.2x safety factor applied once):",
        "- `raw_gpu_h = (compile + (N/32)*t_step + |E|*t_eval + |C|*t_ckpt + load) / 3600`",
        "- `projected_gpu_h = raw_gpu_h * 1.2`",
        "- Pilot gate (G0.8): `projected_gpu_h(2e7) <= 3.0` and cumulative Phase 0 GPU-h <= 8.0.",
        "",
        "| Device | DetOps | Instr | Compile (s) | Step med (ms) | Step p90 (ms) | Eval (s) | Ckpt (s) | Load (s) | Raw 20M (h) | Proj 20M (h, 1.2x) | Pilot <=3h | Proj 64M (h, 1.2x) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['device_kind']} | {r['deterministic_ops']} | {r['instrument']} | "
            f"{r['compile_s']} | {r['step_median_ms']} | {r['step_p90_ms']} | "
            f"{r['eval_s']} | {r['ckpt_s']} | {r['load_s']} | "
            f"{r['raw_gpu_h_20m']} | {r['projected_gpu_h_20m']} | "
            f"{r['pilot_eligible_20m']} | {r['projected_gpu_h_64m']} |"
        )
    report_path.write_text("\n".join(lines) + "\n")
    return {"rows": rows, "csv_path": str(csv_path), "report_path": str(report_path)}
