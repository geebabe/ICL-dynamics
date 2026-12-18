"""G0.5: unit tests for step metrics, eval metrics, SC, G_flip, and data manifest."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ictn.data_manifest import compute_within_between_cosine
from ictn.metrics_eval import (
    compute_g_flip,
    compute_masked_in_context_accuracy,
    compute_softmax_collapse_fraction,
)
from ictn.metrics_step import (
    _leaf_metrics,
    compute_step_metrics_matrix,
    get_tracked_leaf_names,
    project_orthogonal,
)
from ictn.verify_upstream import EXPECTED_MAIN_LEAF_SHAPES, EXPECTED_TOTAL_PARAMS


def test_cosine_alignment_parallel_and_orthogonal():
    w = jnp.array([3.0, 4.0, 0.0], dtype=jnp.float32)

    # g = -cW => cos(W, -g) = +1
    g_neg = -2.5 * w
    d_pos = 0.5 * w
    m_par = np.asarray(_leaf_metrics(w, g_neg, d_pos))
    assert m_par[3] == pytest.approx(1.0, abs=1e-6)  # rho_g
    assert m_par[4] == pytest.approx(1.0, abs=1e-6)  # rho_d

    # g perp W => cos(W, -g) = 0
    g_perp = jnp.array([-4.0, 3.0, 2.0], dtype=jnp.float32)
    m_perp = np.asarray(_leaf_metrics(w, g_perp, g_perp))
    assert m_perp[3] == pytest.approx(0.0, abs=1e-6)
    assert m_perp[4] == pytest.approx(0.0, abs=1e-6)


def test_zero_initialized_bias_no_nan():
    w_zero = jnp.zeros((64,), dtype=jnp.float32)
    g = jnp.ones((64,), dtype=jnp.float32) * 0.1
    d = -g * 0.01
    m = np.asarray(_leaf_metrics(w_zero, g, d))
    assert np.all(np.isfinite(m))
    assert m[0] == 0.0 and m[3] == 0.0 and m[4] == 0.0 and m[5] == 0.0 and m[6] == 0.0


def test_projection_helper_orthogonal():
    rng = np.random.default_rng(42)
    w = jnp.array(rng.normal(size=(16, 8)), dtype=jnp.float32)
    v = jnp.array(rng.normal(size=(16, 8)), dtype=jnp.float32)
    v_perp = project_orthogonal(v, w)
    dot = float(jnp.sum(v_perp * w))
    assert abs(dot) < 1e-5


def test_radial_plus_second_order_decomposition():
    rng = np.random.default_rng(7)
    w = jnp.array(rng.normal(size=(256,)), dtype=jnp.float32) * 2.0
    g = jnp.array(rng.normal(size=(256,)), dtype=jnp.float32)
    # Small update so O(||Delta||^3 / ||W||^2) remainder is tiny
    d = -0.01 * g + 0.005 * w
    m = np.asarray(_leaf_metrics(w, g, d))
    r = m[5]
    second_order = m[6]
    delta_norm_exact = float(jnp.linalg.norm(w + d) - jnp.linalg.norm(w))
    assert delta_norm_exact == pytest.approx(r + second_order, rel=1e-4, abs=1e-6)


def test_softmax_collapse_float32_12800():
    z_sc = np.zeros((2, 12800), dtype=np.float32)
    z_sc[:, 0] = 100.0
    assert compute_softmax_collapse_fraction(z_sc) == pytest.approx(1.0)

    z_no_sc = np.zeros((2, 12800), dtype=np.float32)
    z_no_sc[:, 0] = 1.0
    assert compute_softmax_collapse_fraction(z_no_sc) == pytest.approx(0.0)


def test_masked_accuracy_hand_built_batch():
    # 3 items, 5 classes
    labels = np.array([
        [1, 3, 1],  # in-context {1, 3}, target 1
        [2, 4, 4],  # in-context {2, 4}, target 4
        [0, 2, 0],  # in-context {0, 2}, target 0
    ], dtype=np.int32)
    logits = np.array([
        [10.0, 2.0, 0.0, 1.0, 0.0],   # class 0 out-of-context highest; masked picks 1 (correct)
        [0.0, 0.0, 5.0, 0.0, 3.0],    # masked picks 2 (wrong, target 4)
        [4.0, 9.0, 1.0, 0.0, 0.0],    # class 1 out-of-context highest; masked picks 0 (correct)
    ], dtype=np.float32)
    correct, acc = compute_masked_in_context_accuracy(logits, labels)
    assert np.array_equal(correct, np.array([True, False, True]))
    assert acc == pytest.approx(2.0 / 3.0)


def test_pure_iwl_masked_accuracy_is_identically_zero():
    # Correct label is NEVER in context (pure_iwl)
    rng = np.random.default_rng(123)
    labels = np.array([
        [1, 2, 0],
        [3, 4, 2],
        [0, 1, 4],
        [2, 3, 1],
    ], dtype=np.int32)
    # Even if correct label has huge logit (+50), masking sets it to -1e20!
    logits = rng.normal(size=(4, 5)).astype(np.float32)
    for b in range(4):
        logits[b, labels[b, -1]] = 50.0
    correct, acc = compute_masked_in_context_accuracy(logits, labels)
    assert np.all(~correct)
    assert acc == 0.0


def test_flip_icl_masked_acc_equals_frac_g_flip_gt_0():
    rng = np.random.default_rng(99)
    n = 64
    num_classes = 20
    # Build flip_icl items: two distinct context labels, target = one of them
    labels = np.zeros((n, 3), dtype=np.int32)
    for i in range(n):
        c_pair = rng.choice(num_classes, size=2, replace=False)
        labels[i, 0] = c_pair[0]
        labels[i, 1] = c_pair[1]
        labels[i, 2] = c_pair[rng.integers(0, 2)]

    logits = rng.normal(size=(n, num_classes)).astype(np.float32)
    # Ensure no exact float ties between the two context labels
    for i in range(n):
        if logits[i, labels[i, 0]] == logits[i, labels[i, 1]]:
            logits[i, labels[i, 0]] += 0.1

    _, masked_acc = compute_masked_in_context_accuracy(logits, labels)
    g_flip = compute_g_flip(logits, labels)
    assert masked_acc == pytest.approx(g_flip["frac_gt_0"])


def test_leaf_names_and_qkv_slices_match_main_architecture():
    from ictn.compat import apply_compat_shims
    apply_compat_shims()
    import equinox as eqx
    import main_utils
    import opto

    parser = main_utils.create_parser()
    opto.add_args_to_parser(parser)
    opts = parser.parse_args([
        "--data_type", "file",
        "--pos_embedding_type", "ape",
        "--depth", "2",
        "--d_model", "64",
        "--num_heads", "8",
        "--init_seed", "5",
        "--train_seed", "2",
        "--model_output_classes", "12800",
        "--eval_every", "100000",
    ])
    model = main_utils.get_model_from_opts(opts, input_shape=(512,))
    tracked = get_tracked_leaf_names(model)
    # 16 real leaves + 6 Q/K/V slices + 1 __global__ = 23
    assert len(tracked) == 23
    for name in EXPECTED_MAIN_LEAF_SHAPES:
        assert name in tracked
    assert "transformer.blocks[0].attn.qkv.weight.Q" in tracked
    assert "transformer.blocks[0].attn.qkv.weight.K" in tracked
    assert "transformer.blocks[0].attn.qkv.weight.V" in tracked
    assert "transformer.blocks[1].attn.qkv.weight.Q" in tracked
    assert "__global__" == tracked[-1]

    # Smoke compute_step_metrics_matrix on zero update
    mat = np.asarray(compute_step_metrics_matrix(model, model, model))
    assert mat.shape == (23, 7)
    assert np.all(np.isfinite(mat))
    assert int(sum(int(x.size) for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))) == EXPECTED_TOTAL_PARAMS


def test_within_between_cosine_synthetic():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(550, 1, 64))
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    feat = centers + 0.02 * rng.normal(size=(550, 10, 64))
    stats = compute_within_between_cosine(feat, num_classes_sample=500, seed=0)
    assert stats["sampled_classes"] == 500
    assert stats["within_gt_between"] is True
    assert stats["within_class_cosine_mean"] > 0.9
    assert abs(stats["between_class_cosine_mean"]) < 0.05
