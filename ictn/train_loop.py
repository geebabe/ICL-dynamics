"""Instrumented training loop mirroring upstream `main.run_with_opts`.

Preserves exact upstream per-iteration order: eval -> checkpoint -> step,
reusing upstream `compute_loss`, `evaluate`, `samplers`, `models`, and `opto`.
Guarantees evaluation at the final checkpoint (`final_iter`) before saving it.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import equinox as eqx
import h5py as h5
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ictn.ckpt import load_checkpoint, save_checkpoint
from ictn.compat import apply_compat_shims
from ictn.configs import collect_env_report
from ictn.metrics_eval import (
    _make_batched_aux_fn,
    build_or_load_probe_sets,
    evaluate_probe_metrics,
)
from ictn.metrics_step import (
    compute_step_metrics_matrix,
    flush_step_accumulator,
    get_tracked_leaf_dims,
    get_tracked_leaf_names,
    init_step_accumulator,
    update_step_accumulator,
)
from ictn.paths import get_paths
from ictn.schedules import validate_schedules


def _get_git_sha(repo_dir: Path) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def make_train_step_fn(instrument: bool):
    """Build jitted train_step matching upstream `main.train_step`."""
    apply_compat_shims()
    import main as upstream_main

    if not instrument:
        @eqx.filter_jit
        def train_step_plain(
            model: eqx.Module,
            fwd_fn: Any,
            optimizer: optax.GradientTransformation,
            opt_state: Any,
            microbs: int,
            weight_decay: float,
            x: jax.Array,
            y: jax.Array,
            key: jax.Array,
            acc: Any = None,
        ):
            metrics, new_model, new_opt_state = upstream_main.train_step(
                model=model,
                fwd_fn=fwd_fn,
                optimizer=optimizer,
                opt_state=opt_state,
                microbs=microbs,
                weight_decay=weight_decay,
                x=x,
                y=y,
                key=key,
            )
            return metrics, new_model, new_opt_state, acc, None

        return train_step_plain

    @eqx.filter_jit
    def train_step_instrumented(
        model: eqx.Module,
        fwd_fn: Any,
        optimizer: optax.GradientTransformation,
        opt_state: Any,
        microbs: int,
        weight_decay: float,
        x: jax.Array,
        y: jax.Array,
        key: jax.Array,
        acc: Dict[str, jax.Array],
    ):
        keys = jax.random.split(key, x.shape[0])

        losses = []
        grads = []
        for idx in range(0, x.shape[0], microbs):
            use_x = x[idx : idx + microbs]
            use_y = y[idx : idx + microbs]
            use_keys = keys[idx : idx + microbs]
            mini_loss, mini_grad = upstream_main.compute_loss(
                model, fwd_fn, weight_decay, use_x, use_y, use_keys
            )
            losses.append(mini_loss)
            grads.append(mini_grad)

        loss = jnp.mean(jnp.array(losses))
        avg_fn = lambda *args: jnp.mean(jnp.array(args), axis=0)
        norm_fn = lambda model_like: jnp.sqrt(
            jnp.sum(jnp.array([jnp.sum(arr) for arr in jax.tree_util.tree_flatten(model_like)[0]]))
        )

        grad = jax.tree_util.tree_map(avg_fn, *grads)
        grad_norm = norm_fn(jax.tree_util.tree_map(lambda v: v**2, grad))
        grads_dev = [jax.tree_util.tree_map(lambda a, b: (a - b) ** 2, g, grad) for g in grads]
        grad_batch_var = jax.tree_util.tree_map(avg_fn, *grads_dev)
        grad_batch_stddev = norm_fn(grad_batch_var)

        update, new_opt_state = optimizer.update(grad, opt_state)
        new_model = eqx.apply_updates(model, update)

        step_mat = compute_step_metrics_matrix(model, grad, new_model)
        new_acc = update_step_accumulator(acc, step_mat)

        return (
            {
                "loss": loss,
                "grad_norm": grad_norm,
                "grad_batch_stddev": grad_batch_stddev,
            },
            new_model,
            new_opt_state,
            new_acc,
            step_mat,
        )

    return train_step_instrumented


def _resolve_schedules(opts) -> Tuple[List[int], List[int]]:
    if opts.eval_sched is not None:
        eval_sched = [int(x) for x in sorted(opts.eval_sched)]
    elif opts.eval_every is not None:
        eval_sched = [int(x) for x in np.arange(0, opts.train_iters, opts.eval_every)]
    else:
        raise ValueError("eval_sched or eval_every must be specified")

    if opts.ckpt_sched is not None:
        ckpt_sched = [int(x) for x in sorted(opts.ckpt_sched)]
    elif opts.ckpt_every is not None:
        ckpt_sched = [int(x) for x in np.arange(0, opts.train_iters, opts.ckpt_every)]
    else:
        ckpt_sched = [int(opts.train_iters * 2)]

    return eval_sched, ckpt_sched


def _write_upstream_eval_to_log(
    log_path: Path,
    iter_val: int,
    eval_out: Dict[str, Dict[str, jax.Array]],
    train_metrics: Dict[str, List[Any]],
    all_train_metrics: List[str],
) -> None:
    with h5.File(log_path, "a") as results:
        for k, ev_dict in eval_out.items():
            for m, val in ev_dict.items():
                addr = f"{k}/{m}"
                arr = np.asarray(val)
                if addr in results:
                    results[addr].resize(results[addr].shape[0] + 1, axis=0)
                    results[addr][-1] = arr
                else:
                    results.create_dataset(
                        addr,
                        data=np.broadcast_to(arr, (1, len(arr))),
                        maxshape=(None, len(arr)),
                    )
        results["eval_iter"].resize(results["eval_iter"].shape[0] + 1, axis=0)
        results["eval_iter"][-1] = int(iter_val)

        if len(train_metrics["iter"]) > 0:
            for m in train_metrics:
                dname = f"train_{m}"
                vals = [float(x) for x in train_metrics[m]] if m != "iter" else [int(x) for x in train_metrics[m]]
                results[dname].resize(results[dname].shape[0] + len(vals), axis=0)
                results[dname][-len(vals) :] = vals
                train_metrics[m] = []


def _append_dataset(group: h5.Group, name: str, row: np.ndarray) -> None:
    arr = np.asarray(row)
    if name in group:
        ds = group[name]
        ds.resize(ds.shape[0] + 1, axis=0)
        ds[-1] = arr
    else:
        group.create_dataset(
            name,
            data=arr[None, ...],
            maxshape=(None, *arr.shape),
        )


def _append_scalar(group: h5.Group, name: str, val: float | int, dtype: Any) -> None:
    if name in group:
        ds = group[name]
        ds.resize(ds.shape[0] + 1, axis=0)
        ds[-1] = val
    else:
        group.create_dataset(
            name,
            data=np.array([val], dtype=dtype),
            maxshape=(None,),
        )


def _write_probe_eval_to_metrics(
    metrics_path: Path,
    iter_val: int,
    probe_out: Dict[str, Any],
) -> None:
    with h5.File(metrics_path, "a") as f:
        eval_grp = f.require_group("eval")
        _append_scalar(eval_grp, "iter", int(iter_val), np.int64)

        params_grp = eval_grp.require_group("params")
        for pname, pval in probe_out["params"].items():
            _append_scalar(params_grp, pname, float(pval), np.float32)

        for ev_name, ev_metrics in probe_out["evaluators"].items():
            ev_grp = eval_grp.require_group(ev_name)
            for mname, mval in ev_metrics.items():
                if isinstance(mval, np.ndarray):
                    _append_dataset(ev_grp, mname, mval.astype(np.float32))
                else:
                    _append_scalar(ev_grp, mname, float(mval), np.float32)


def _write_step_window_to_metrics(
    metrics_path: Path,
    start_iter: int,
    end_iter: int,
    count: int,
    mean_mat: np.ndarray,
    strided_items: List[Tuple[int, jax.Array]],
) -> None:
    with h5.File(metrics_path, "a") as f:
        if count > 0:
            win_grp = f.require_group("step_windows")
            _append_scalar(win_grp, "start_iter", int(start_iter), np.int64)
            _append_scalar(win_grp, "end_iter", int(end_iter), np.int64)
            _append_scalar(win_grp, "count", int(count), np.int64)
            _append_dataset(win_grp, "mean", mean_mat.astype(np.float32))

        if strided_items:
            str_grp = f.require_group("step_strided")
            iters = np.array([it for it, _ in strided_items], dtype=np.int64)
            vals = np.stack([np.asarray(mat, dtype=np.float32) for _, mat in strided_items], axis=0)
            if "iter" in str_grp:
                ds_it = str_grp["iter"]
                old_n = ds_it.shape[0]
                ds_it.resize(old_n + len(iters), axis=0)
                ds_it[old_n:] = iters
                ds_v = str_grp["values"]
                ds_v.resize(old_n + len(vals), axis=0)
                ds_v[old_n:] = vals
            else:
                str_grp.create_dataset("iter", data=iters, maxshape=(None,))
                str_grp.create_dataset(
                    "values", data=vals, maxshape=(None, *vals.shape[1:])
                )


def run_instrumented(
    opts,
    *,
    instrument: bool = True,
    probe_size: int = 1024,
    probe_sets_path: Optional[Path] = None,
    strided_every: int = 100,
    validate_aligned_schedules: bool = True,
    data_manifest_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Run training with optional on-device step/eval instrumentation.

    Mirrors upstream `main.run_with_opts` bit-for-bit on CPU for parameters,
    optimizer states, and upstream `log.h5` evaluations.
    """
    apply_compat_shims()
    import main as upstream_main
    import main_utils
    import opto
    import samplers

    # Work on a shallow copy of opts to avoid mutating caller's Namespace PRNGKeys
    import copy
    opts = copy.deepcopy(opts)

    if opts.config_from_file is not None:
        opts = main_utils.get_opts_from_json_file(opts.config_from_file)
        opts.config_from_file = None

    if opts.train_microbs is None:
        opts.train_microbs = opts.train_bs
    else:
        if opts.train_bs % opts.train_microbs > 0:
            new_bs = opts.train_microbs * ((opts.train_bs // opts.train_microbs) + 1)
            opts.train_bs = new_bs

    main_utils.check_opts(opts)

    if opts.disable_jit:
        jax.config.update("jax_disable_jit", True)

    eval_sched, ckpt_sched = _resolve_schedules(opts)
    opts.eval_sched = eval_sched
    opts.eval_every = None
    opts.eval_sched_file = None
    opts.ckpt_sched = ckpt_sched
    opts.ckpt_every = None
    opts.ckpt_sched_file = None

    if validate_aligned_schedules:
        has_real_ckpt = len(ckpt_sched) > 0 and ckpt_sched[-1] <= opts.train_iters
        if has_real_ckpt:
            validate_schedules(
                eval_sched,
                ckpt_sched,
                train_iters=opts.train_iters,
                train_bs=opts.train_bs,
                require_final=True,
            )

    if opts.model_output_classes is None:
        opts.model_output_classes = opts.fs_relabel if opts.fs_relabel > 0 else opts.class_split[0]

    run_name = opts.run if opts.raw_name else f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{opts.run}"
    run_folder = Path(opts.base_folder) / run_name
    run_folder.mkdir(parents=True, exist_ok=True)
    ckpt_folder = run_folder / "checkpoints"
    ckpt_folder.mkdir(parents=True, exist_ok=True)

    paths = get_paths()
    env_report = collect_env_report(run_folder / "env_report.json")

    config_dict = dict(vars(opts))
    config_dict["ictn_meta"] = {
        "instrument": bool(instrument),
        "probe_size": int(probe_size),
        "strided_every": int(strided_every),
        "E": eval_sched,
        "C": ckpt_sched,
        "our_git_sha": _get_git_sha(paths.repo_root),
        "upstream_git_sha": _get_git_sha(paths.upstream_dir),
        "data_manifest_hash": data_manifest_hash,
    }
    (run_folder / "config.json").write_text(json.dumps(config_dict, indent="\t") + "\n")

    opts.train_seed = jax.random.PRNGKey(opts.train_seed)
    opts.eval_seed = jax.random.PRNGKey(opts.eval_seed)

    # Data & samplers (identical to upstream main.py)
    data = main_utils.get_data_from_opts(opts)
    splits = main_utils.get_splits_from_opts(opts, data.shape)

    zipf_ranks = jnp.arange(1, opts.class_split[0] + 1, dtype=jnp.float32)
    zipf_probs = 1 / zipf_ranks ** opts.zipf_alpha
    train_class_distr = zipf_probs / jnp.sum(zipf_probs)

    assert len(opts.pt_burstiness) == len(opts.mixing_coeffs)
    train_samplers = []
    for idx in range(len(opts.mixing_coeffs)):
        train_samplers.append(
            partial(
                samplers.get_constant_burst_seq_idxs,
                classes=splits["class"]["train"],
                class_distr=train_class_distr,
                num_seqs=opts.train_bs,
                context_len=opts.train_context_len,
                burstiness=opts.pt_burstiness[idx],
                distractor=upstream_main.smart_index(opts.pt_distract, idx, 1),
                no_support=upstream_main.smart_index(opts.pt_no_support, idx, 0),
                unique_rest=upstream_main.smart_index(opts.pt_unique_rest, idx, 0),
            )
        )
    train_class_sampler = partial(
        samplers.get_mixed_seq_idxs,
        mix_probabilities=jnp.array(opts.mixing_coeffs),
        mix_substrate_fns=train_samplers,
    )
    train_exemplar_sampler = partial(
        samplers.get_exemplar_inds,
        allowed_inds=splits["exemplar"]["train"],
        match_query_and_distractors=opts.match_query_and_distractors,
    )
    train_data_sampler = jax.jit(
        partial(
            samplers.make_data_sampler(
                train_class_sampler,
                train_exemplar_sampler,
                fs_relabel=splits["relabeling"]["train"],
                noise_scale=opts.noise_scale_train,
                assign_query_label_random=opts.assign_query_label_random,
            ),
            data=data,
        )
    )

    train_data_seed, train_model_seed = jax.random.split(opts.train_seed, 2)
    eval_data_seed, eval_model_seed = jax.random.split(opts.eval_seed, 2)

    # Eval data (identical to upstream main.py)
    eval_data: Dict[str, Dict[str, jax.Array]] = {}
    if opts.load_eval_data is not None:
        for eval_file in opts.load_eval_data:
            with h5.File(eval_file, "r") as eval_h5:
                for k in eval_h5:
                    if k in eval_data:
                        raise ValueError(f"Duplicate eval key {k}")
                    eval_data[k] = {
                        "examples": jnp.array(eval_h5[f"{k}/examples"]),
                        "labels": jnp.array(eval_h5[f"{k}/labels"]),
                    }

    eval_data_seeds = jax.random.split(eval_data_seed, len(opts.pe_names))
    for idx, name in enumerate(opts.pe_names):
        if name in eval_data:
            raise ValueError(f"Overlapping evaluator name {name}")
        classes = splits["class"][opts.pe_classes[idx]]
        eval_class_sampler = partial(
            samplers.get_constant_burst_seq_idxs,
            classes=classes,
            class_distr=jnp.ones(len(classes)) / len(classes),
            num_seqs=opts.eval_iters,
            context_len=upstream_main.smart_index(opts.pe_context_len, idx, opts.train_context_len),
            burstiness=opts.pe_burstiness[idx],
            distractor=upstream_main.smart_index(opts.pe_distract, idx, 1),
            no_support=upstream_main.smart_index(opts.pe_no_support, idx, 0),
            unique_rest=upstream_main.smart_index(opts.pe_unique_rest, idx, 0),
        )
        allowed_inds = splits["exemplar"][opts.pe_exemplars[idx]]
        eval_exemplar_sampler = partial(
            samplers.get_exemplar_inds,
            allowed_inds=allowed_inds,
            match_query_and_distractors=opts.match_query_and_distractors,
        )
        eval_data_sampler = samplers.make_data_sampler(
            eval_class_sampler,
            eval_exemplar_sampler,
            fs_relabel=splits["relabeling"][
                upstream_main.smart_index(opts.pe_fs_relabel_scheme, idx, "None")
            ],
            noise_scale=upstream_main.smart_index(opts.pe_noise_scale, idx, opts.noise_scale_train),
            assign_query_label_random=upstream_main.smart_index(
                opts.pe_assign_query_label_random, idx, 0
            ),
        )
        eval_data[name] = eval_data_sampler(eval_data_seeds[idx], data)

    if opts.save_eval_data is not None:
        fname = run_folder / opts.save_eval_data
        with h5.File(fname, "w") as f:
            for k, v in eval_data.items():
                for s, arr in v.items():
                    f.create_dataset(f"{k}/{s}", data=arr)

    # Probe sets for metrics_eval
    probe_sets: Optional[Dict[str, Dict[str, jax.Array]]] = None
    if instrument:
        effective_probe_path = probe_sets_path or (run_folder / "probe_sets.h5")
        probe_sets = build_or_load_probe_sets(
            eval_data, probe_size=probe_size, seed=0, save_path=effective_probe_path
        )

    # Model & optimizer
    fwd_fn_to_use = opto.make_fn_from_opts(opts)
    if opts.load_from_ckpt is not None:
        assert opts.load_from_ckpt_cfg is not None
        load_opts = main_utils.get_opts_from_json_file(opts.load_from_ckpt_cfg)
        model = main_utils.get_model_from_opts(load_opts)
    else:
        model = main_utils.get_model_from_opts(opts, input_shape=(data.shape[-1],))

    optimizer = main_utils.get_optimizer_from_opts(opts)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    start_iter = 0
    if opts.load_from_ckpt is not None:
        ckpt = load_checkpoint(
            opts.load_from_ckpt,
            model_template=model,
            opt_state_template=opt_state,
            eval_model_seed_template=eval_model_seed,
            train_data_seed_template=train_data_seed,
            train_model_seed_template=train_model_seed,
        )
        start_iter = int(ckpt["iter"])
        if not opts.no_load_seeds:
            eval_model_seed = ckpt["seeds"]["eval_model_seed"]
            train_data_seed = ckpt["seeds"]["train_data_seed"]
            train_model_seed = ckpt["seeds"]["train_model_seed"]
        if not opts.no_load_opt_state:
            opt_state = ckpt["opt_state"]
        model = ckpt["model"]

    eval_ind = int(np.searchsorted(opts.eval_sched, start_iter))
    ckpt_ind = int(np.searchsorted(opts.ckpt_sched, start_iter))

    # Initialize log.h5
    log_path = run_folder / "log.h5"
    train_metrics: Dict[str, List[Any]] = {m: [] for m in upstream_main.ALL_TRAIN_METRICS}
    train_metrics["iter"] = []
    with h5.File(log_path, "a") as results:
        for m in train_metrics:
            if f"train_{m}" not in results:
                results.create_dataset(f"train_{m}", shape=(0,), maxshape=(None,), dtype=float)
        if "eval_iter" not in results:
            results.create_dataset("eval_iter", shape=(0,), maxshape=(None,), dtype=int)

    # Initialize metrics.h5 & step instrumentation
    metrics_path = run_folder / "metrics.h5"
    leaf_names = get_tracked_leaf_names(model)
    leaf_dims = get_tracked_leaf_dims(model)
    if instrument:
        with h5.File(metrics_path, "a") as mf:
            mf.attrs["leaf_names"] = json.dumps(leaf_names)
            mf.attrs["leaf_dims"] = np.array(leaf_dims, dtype=np.int64)
            mf.attrs["eval_sched"] = np.array(opts.eval_sched, dtype=np.int64)
            mf.attrs["ckpt_sched"] = np.array(opts.ckpt_sched, dtype=np.int64)
            mf.attrs["strided_every"] = int(strided_every)
        acc = init_step_accumulator(len(leaf_names))
        batched_aux_fn = _make_batched_aux_fn(fwd_fn_to_use)
    else:
        acc = None
        batched_aux_fn = None

    step_fn = make_train_step_fn(instrument=instrument)
    window_start_iter = start_iter
    strided_buffer: List[Tuple[int, jax.Array]] = []
    step_count = 0
    last_i: Optional[int] = None

    def _run_eval_point(at_iter: int) -> None:
        nonlocal eval_model_seed, acc, window_start_iter, strided_buffer
        eval_model_seed, current_eval_seed = jax.random.split(eval_model_seed, 2)
        out = upstream_main.evaluate(
            model=model,
            fwd_fn=fwd_fn_to_use,
            key=current_eval_seed,
            eval_data=eval_data,
            eval_batch_size=opts.eval_bs,
        )
        _write_upstream_eval_to_log(
            log_path, at_iter, out, train_metrics, upstream_main.ALL_TRAIN_METRICS
        )
        if instrument and probe_sets is not None:
            mean_mat, cnt, acc = flush_step_accumulator(acc)
            _write_step_window_to_metrics(
                metrics_path,
                start_iter=window_start_iter,
                end_iter=at_iter,
                count=cnt,
                mean_mat=mean_mat,
                strided_items=strided_buffer,
            )
            strided_buffer = []
            window_start_iter = at_iter

            probe_out = evaluate_probe_metrics(
                model=model,
                fwd_fn=fwd_fn_to_use,
                probe_sets=probe_sets,
                key=current_eval_seed,
                eval_batch_size=min(256, opts.eval_bs),
                batched_aux_fn=batched_aux_fn,
            )
            _write_probe_eval_to_metrics(metrics_path, at_iter, probe_out)

    # Main training loop: eval -> checkpoint -> step
    for i in range(start_iter, opts.train_iters, opts.train_bs):
        last_i = i
        if eval_ind < len(opts.eval_sched) and i >= opts.eval_sched[eval_ind]:
            _run_eval_point(i)
            eval_ind += 1

        if ckpt_ind < len(opts.ckpt_sched) and i >= opts.ckpt_sched[ckpt_ind]:
            save_checkpoint(
                ckpt_folder,
                iteration=i,
                model=model,
                opt_state=opt_state,
                eval_model_seed=eval_model_seed,
                train_data_seed=train_data_seed,
                train_model_seed=train_model_seed,
            )
            ckpt_ind += 1

        train_data_seed, current_data_seed = jax.random.split(train_data_seed)
        batch = train_data_sampler(current_data_seed)

        train_model_seed, current_model_seed = jax.random.split(train_model_seed)
        step_metrics, model, opt_state, acc, step_mat = step_fn(
            model,
            fwd_fn_to_use,
            optimizer,
            opt_state,
            opts.train_microbs,
            opts.weight_decay,
            batch["examples"],
            batch["labels"],
            current_model_seed,
            acc,
        )
        iter_after = i + opts.train_bs
        train_metrics["iter"].append(iter_after)
        for m, val in step_metrics.items():
            train_metrics[m].append(val)

        if instrument and step_mat is not None and (step_count % strided_every == 0):
            strided_buffer.append((iter_after, step_mat))
        step_count += 1

    final_iter = (last_i + opts.train_bs) if last_i is not None else start_iter

    # Guarantee evaluation at final checkpoint before saving final checkpoint
    already_evaluated_final = False
    if last_i is None and log_path.exists():
        with h5.File(log_path, "r") as lf:
            if "eval_iter" in lf and len(lf["eval_iter"]) > 0:
                already_evaluated_final = int(lf["eval_iter"][-1]) == int(final_iter)

    if last_i is not None or (
        not already_evaluated_final
        and eval_ind < len(opts.eval_sched)
        and final_iter >= opts.eval_sched[eval_ind]
    ):
        _run_eval_point(final_iter)
        while eval_ind < len(opts.eval_sched) and opts.eval_sched[eval_ind] <= final_iter:
            eval_ind += 1

    if opts.ckpt_sched[-1] <= opts.train_iters and last_i is not None:
        save_checkpoint(
            ckpt_folder,
            iteration=final_iter,
            model=model,
            opt_state=opt_state,
            eval_model_seed=eval_model_seed,
            train_data_seed=train_data_seed,
            train_model_seed=train_model_seed,
        )

    return {
        "run_folder": str(run_folder),
        "log_path": str(log_path),
        "metrics_path": str(metrics_path) if instrument else None,
        "ckpt_folder": str(ckpt_folder),
        "final_iter": int(final_iter),
        "steps_executed": int(step_count),
        "env_report": env_report,
        "model": model,
        "opt_state": opt_state,
    }
