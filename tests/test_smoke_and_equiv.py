"""G0.2 (CPU smoke), G0.4a (flip spot-check), and G0.4 (200-step bitwise equivalence)."""

from pathlib import Path

import equinox as eqx
import h5py as h5
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ictn.compat import apply_compat_shims
from ictn.configs import build_file_smoke_opts, build_onehot_smoke_opts
from ictn.paths import get_paths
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


def test_upstream_onehot_bug_witnessed(tmp_path):
    """Documented upstream bug: `models.py:646` raises UnboundLocalError for example_type='onehot'."""
    apply_compat_shims()
    import main as upstream_main

    opts = build_onehot_smoke_opts(
        base_folder=tmp_path,
        run_name="upstream_onehot",
        num_classes=32,
        train_iters=101,
        eval_every=50,
    )
    with pytest.raises(UnboundLocalError, match="embed_init"):
        upstream_main.run_with_opts(opts)


def test_upstream_cpu_smoke_101_shipped_omniglot(tmp_path):
    """G0.2: upstream run_with_opts with --train_iters 101 --eval_every 50 on shipped Omniglot h5."""
    apply_compat_shims()
    import main as upstream_main

    shipped_h5 = get_paths().upstream_dir / "omniglot_resnet18_randomized_order_s0.h5"
    assert shipped_h5.exists()

    opts = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=shipped_h5,
        run_name="upstream_smoke_file",
        class_split=(1600, 0, 23),
        exemplar_split=(5, 0, 0),
        train_iters=101,
        eval_every=50,
        eval_iters=64,
        eval_bs=32,
    )
    upstream_main.run_with_opts(opts)
    log_file = tmp_path / "upstream_smoke_file" / "log.h5"
    assert log_file.exists()
    with h5.File(log_file, "r") as f:
        assert list(f["eval_iter"][:]) == [0, 64, 128]


def test_flip_spot_check_20_items():
    """G0.4a: spot-check 20 flip_icl items for exact samplers.fewshot_fliplabels semantics."""
    apply_compat_shims()
    import samplers

    num_classes = 64
    classes = jnp.arange(num_classes)
    class_distr = jnp.ones(num_classes) / num_classes
    key = jax.random.PRNGKey(1)

    class_out = samplers.get_constant_burst_seq_idxs(
        key=key,
        classes=classes,
        class_distr=class_distr,
        num_seqs=20,
        context_len=2,
        burstiness=1,
        distractor=1,
        no_support=0,
        unique_rest=0,
    )
    raw_labels = np.asarray(class_out["class_idxs"])   # (20, 3)
    idx_types = np.asarray(class_out["idx_types"])     # (20, 3)
    flipped = np.asarray(samplers.fewshot_fliplabels(**class_out))

    assert raw_labels.shape == (20, 3)
    for b in range(20):
        bursty_pos = np.where(idx_types[b] == samplers.ItemType.BURSTY)[0]
        dist_pos = np.where(idx_types[b] == samplers.ItemType.DISTRACTOR)[0]
        query_pos = np.where(idx_types[b] == samplers.ItemType.QUERY)[0]
        assert len(bursty_pos) == 1 and len(dist_pos) == 1 and len(query_pos) == 1

        orig_query_class = raw_labels[b, query_pos[0]]
        orig_dist_class = raw_labels[b, dist_pos[0]]
        assert orig_query_class != orig_dist_class

        assert flipped[b, bursty_pos[0]] == orig_dist_class
        assert flipped[b, dist_pos[0]] == orig_query_class
        assert flipped[b, query_pos[0]] == orig_dist_class


def test_g04_200_step_bitwise_equivalence_cpu(tmp_path):
    """G0.4: 200 steps on CPU: upstream vs instrument=False vs instrument=True are bitwise identical."""
    apply_compat_shims()
    import main as upstream_main

    data_h5 = _make_synthetic_h5(tmp_path / "synth.h5")
    train_iters = 200 * 32  # 6,400 sequences = 200 steps
    e_sched, c_sched = build_custom_schedules(
        eval_points=[0, 3200, train_iters],
        ckpt_points=[3200, train_iters],
        train_iters=train_iters,
    )

    opts_up = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="up_200",
        train_iters=train_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_sched,
        ckpt_sched=c_sched,
    )
    opts_off = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="off_200",
        train_iters=train_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_sched,
        ckpt_sched=c_sched,
    )
    opts_on = build_file_smoke_opts(
        base_folder=tmp_path,
        data_file=data_h5,
        run_name="on_200",
        train_iters=train_iters,
        eval_iters=64,
        eval_bs=32,
        eval_sched=e_sched,
        ckpt_sched=c_sched,
    )

    upstream_main.run_with_opts(opts_up)
    res_off = run_instrumented(opts_off, instrument=False, probe_size=64)
    res_on = run_instrumented(opts_on, instrument=True, probe_size=64, strided_every=50)

    ckpt_up = eqx.tree_deserialise_leaves(
        str(tmp_path / "up_200" / "checkpoints" / f"{train_iters:011d}.eqx"),
        {
            "iter": -1,
            "seeds": {
                "eval_model_seed": jax.random.PRNGKey(0),
                "train_data_seed": jax.random.PRNGKey(0),
                "train_model_seed": jax.random.PRNGKey(0),
            },
            "opt_state": res_on["opt_state"],
            "model": res_on["model"],
        },
    )
    for a, b, c in zip(
        _flatten_arrays(ckpt_up["model"]),
        _flatten_arrays(res_off["model"]),
        _flatten_arrays(res_on["model"]),
    ):
        assert np.array_equal(a, b), "instrument=False diverged from upstream!"
        assert np.array_equal(a, c), "instrument=True diverged from upstream!"

    with (
        h5.File(tmp_path / "up_200" / "log.h5", "r") as f_up,
        h5.File(tmp_path / "off_200" / "log.h5", "r") as f_off,
        h5.File(tmp_path / "on_200" / "log.h5", "r") as f_on,
    ):
        assert np.array_equal(f_up["eval_iter"][:], f_off["eval_iter"][:])
        assert np.array_equal(f_up["eval_iter"][:], f_on["eval_iter"][:])
        assert list(f_on["eval_iter"][:]) == [0, 3200, 6400]
        for ev in ("train_eval", "iwl_copy_avail", "flip_icl", "icl", "pure_iwl"):
            for m in ("loss", "acc", "in_context_acc"):
                assert np.array_equal(f_up[f"{ev}/{m}"][:], f_off[f"{ev}/{m}"][:])
                assert np.array_equal(f_up[f"{ev}/{m}"][:], f_on[f"{ev}/{m}"][:])

    with h5.File(tmp_path / "on_200" / "metrics.h5", "r") as mf:
        assert list(mf["eval/iter"][:]) == [0, 3200, 6400]
        assert "masked_acc" not in mf["eval/pure_iwl"]
        assert "full_vocab_acc" in mf["eval/pure_iwl"]
        assert "g_flip_median" in mf["eval/flip_icl"]
        assert list(mf["step_windows/start_iter"][:]) == [0, 3200]
        assert list(mf["step_windows/end_iter"][:]) == [3200, 6400]
        assert list(mf["step_windows/count"][:]) == [100, 100]
        assert list(mf["step_strided/iter"][:]) == [32, 1632, 3232, 4832]
