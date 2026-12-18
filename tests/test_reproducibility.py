"""G0.6a (determinism), G0.6b (schedule-sync), and G0.6c (resume at 50,016) on CPU."""

from pathlib import Path

import equinox as eqx
import h5py as h5
import jax
import jax.numpy as jnp
import numpy as np

from ictn.ckpt import load_checkpoint
from ictn.compat import apply_compat_shims
from ictn.configs import build_file_smoke_opts
from ictn.metrics_eval import build_or_load_probe_sets, evaluate_probe_metrics
from ictn.schedules import build_custom_schedules
from ictn.train_loop import run_instrumented


def _flatten_arrays(pytree):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(eqx.filter(pytree, eqx.is_array))]


def _make_synthetic_h5(path: Path, num_classes: int = 64, num_exemplars: int = 5, dim: int = 64) -> Path:
    rng = np.random.default_rng(0)
    feat = rng.normal(size=(num_classes, num_exemplars, dim)).astype(np.float32)
    with h5.File(path, "w") as f:
        f.create_dataset("resnet18/224/feat", data=feat)
    return path


def test_g06a_cpu_determinism_1e5(tmp_path):
    """G0.6a: two runs with identical seeds to 1e5 sequences produce bitwise-identical params & evals."""
    data_h5 = _make_synthetic_h5(tmp_path / "synth.h5")
    train_iters = 100_000
    e_sched, c_sched = build_custom_schedules(
        eval_points=[0, train_iters],
        ckpt_points=[train_iters],
        train_iters=train_iters,
    )
    opts1 = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="det_a",
        train_iters=train_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_sched,
        ckpt_sched=c_sched,
    )
    opts2 = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="det_b",
        train_iters=train_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_sched,
        ckpt_sched=c_sched,
    )
    res1 = run_instrumented(opts1, instrument=True, probe_size=64)
    res2 = run_instrumented(opts2, instrument=True, probe_size=64)

    for a, b in zip(_flatten_arrays(res1["model"]), _flatten_arrays(res2["model"])):
        assert np.array_equal(a, b)

    with (
        h5.File(tmp_path / "det_a" / "metrics.h5", "r") as m1,
        h5.File(tmp_path / "det_b" / "metrics.h5", "r") as m2,
    ):
        assert np.array_equal(m1["eval/iter"][:], m2["eval/iter"][:])
        assert np.array_equal(m1["eval/flip_icl/g_flip_median"][:], m2["eval/flip_icl/g_flip_median"][:])
        assert np.array_equal(m1["step_windows/mean"][:], m2["step_windows/mean"][:])


def test_g06b_schedule_sync_and_final_eval(tmp_path):
    """G0.6b: run to 4e5 with E=C=every 1e5; reload every ckpt (incl. final) and verify bitwise eval."""
    apply_compat_shims()
    import main as upstream_main
    import opto

    data_h5 = _make_synthetic_h5(tmp_path / "synth.h5")
    train_iters = 400_000
    points = [0, 100_000, 200_000, 300_000, 400_000]
    e_sched, c_sched = build_custom_schedules(
        eval_points=points, ckpt_points=points, train_iters=train_iters
    )
    opts_gen = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="sync_run",
        train_iters=train_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_sched,
        ckpt_sched=c_sched,
    )
    opts_gen.save_eval_data = "eval_data.h5"
    res = run_instrumented(opts_gen, instrument=True, probe_size=64)

    with h5.File(tmp_path / "sync_run" / "eval_data.h5", "r") as ef:
        eval_data = {
            k: {"examples": jnp.array(ef[f"{k}/examples"]), "labels": jnp.array(ef[f"{k}/labels"])}
            for k in ef.keys()
        }
    probe_sets = build_or_load_probe_sets(
        eval_data, probe_size=64, save_path=tmp_path / "sync_run" / "probe_sets.h5"
    )
    fwd_fn = opto.make_fn_from_opts(opts_gen)

    with (
        h5.File(tmp_path / "sync_run" / "log.h5", "r") as lf,
        h5.File(tmp_path / "sync_run" / "metrics.h5", "r") as mf,
    ):
        assert list(lf["eval_iter"][:]) == points
        assert list(mf["eval/iter"][:]) == points

        for idx, pt in enumerate(points):
            ckpt_path = tmp_path / "sync_run" / "checkpoints" / f"{pt:011d}.eqx"
            assert ckpt_path.exists(), f"Missing checkpoint at {pt}"
            ckpt = load_checkpoint(
                ckpt_path,
                model_template=res["model"],
                opt_state_template=res["opt_state"],
                eval_model_seed_template=jax.random.PRNGKey(0),
                train_data_seed_template=jax.random.PRNGKey(0),
                train_model_seed_template=jax.random.PRNGKey(0),
            )
            assert int(ckpt["iter"]) == pt
            assert int(lf["eval_iter"][idx]) == pt

            re_out = upstream_main.evaluate(
                model=ckpt["model"],
                fwd_fn=fwd_fn,
                key=ckpt["seeds"]["eval_model_seed"],
                eval_data=eval_data,
                eval_batch_size=32,
            )
            for ev in ("train_eval", "iwl_copy_avail", "flip_icl", "icl", "pure_iwl"):
                assert np.array_equal(np.asarray(re_out[ev]["acc"]), lf[f"{ev}/acc"][idx])
                assert np.array_equal(
                    np.asarray(re_out[ev]["in_context_acc"]), lf[f"{ev}/in_context_acc"][idx]
                )

            re_probe = evaluate_probe_metrics(
                model=ckpt["model"],
                fwd_fn=fwd_fn,
                probe_sets=probe_sets,
                key=ckpt["seeds"]["eval_model_seed"],
                eval_batch_size=32,
            )
            assert np.float32(re_probe["evaluators"]["flip_icl"]["g_flip_median"]) == mf["eval/flip_icl/g_flip_median"][idx]
            assert np.float32(re_probe["evaluators"]["pure_iwl"]["full_vocab_acc"]) == mf["eval/pure_iwl/full_vocab_acc"][idx]


def test_g06c_cpu_resume_at_50016_to_1e5(tmp_path):
    """G0.6c: uninterrupted A to 1e5 vs B stopped at 50,016 (1563*32) and resumed to 1e5."""
    data_h5 = _make_synthetic_h5(tmp_path / "synth.h5")
    resume_boundary = 50_016  # 1,563 * 32, aligned to batch size 32
    assert resume_boundary % 32 == 0
    final_iters = 100_000

    e_full, c_full = build_custom_schedules(
        eval_points=[0, resume_boundary, final_iters],
        ckpt_points=[resume_boundary, final_iters],
        train_iters=final_iters,
    )
    opts_a = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="run_a_full",
        train_iters=final_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_full,
        ckpt_sched=c_full,
    )
    res_a = run_instrumented(opts_a, instrument=True, probe_size=64)

    e_part1, c_part1 = build_custom_schedules(
        eval_points=[0, resume_boundary],
        ckpt_points=[resume_boundary],
        train_iters=resume_boundary,
    )
    opts_b1 = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="run_b_part1",
        train_iters=resume_boundary,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_part1,
        ckpt_sched=c_part1,
    )
    run_instrumented(opts_b1, instrument=True, probe_size=64)

    opts_b2 = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="run_b_resumed",
        train_iters=final_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_full,
        ckpt_sched=c_full,
    )
    opts_b2.load_from_ckpt = str(
        tmp_path / "run_b_part1" / "checkpoints" / f"{resume_boundary:011d}.eqx"
    )
    opts_b2.load_from_ckpt_cfg = str(tmp_path / "run_b_part1" / "config.json")
    opts_b2.no_load_opt_state = False
    opts_b2.no_load_seeds = False
    res_b2 = run_instrumented(opts_b2, instrument=True, probe_size=64)

    for pa, pb in zip(_flatten_arrays(res_a["model"]), _flatten_arrays(res_b2["model"])):
        assert np.array_equal(pa, pb)
    for oa, ob in zip(_flatten_arrays(res_a["opt_state"]), _flatten_arrays(res_b2["opt_state"])):
        assert np.array_equal(oa, ob)

    with (
        h5.File(tmp_path / "run_a_full" / "log.h5", "r") as la,
        h5.File(tmp_path / "run_b_resumed" / "log.h5", "r") as lb,
        h5.File(tmp_path / "run_a_full" / "metrics.h5", "r") as ma,
        h5.File(tmp_path / "run_b_resumed" / "metrics.h5", "r") as mb,
    ):
        assert list(la["eval_iter"][:]) == [0, resume_boundary, final_iters]
        assert list(lb["eval_iter"][:]) == [resume_boundary, final_iters]
        for ev in ("train_eval", "iwl_copy_avail", "flip_icl", "icl", "pure_iwl"):
            assert np.array_equal(la[f"{ev}/acc"][1:], lb[f"{ev}/acc"][:])
            assert np.array_equal(la[f"{ev}/in_context_acc"][1:], lb[f"{ev}/in_context_acc"][:])
        assert np.array_equal(
            ma["eval/flip_icl/g_flip_median"][1:], mb["eval/flip_icl/g_flip_median"][:]
        )
