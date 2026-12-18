"""G0.5 & G0.7: schedule validation and single-application 1.2x GPU safety factor tests."""

import pytest

from ictn.profile import ProfileMeasurement, compute_gpu_projection
from ictn.schedules import (
    build_branch_schedules,
    build_custom_schedules,
    build_production_schedules,
    validate_schedules,
)


def test_schedules_reject_non_multiples_of_32():
    with pytest.raises(ValueError, match="not divisible by train_bs=32"):
        validate_schedules([0, 50_000, 100_000], [50_000, 100_000], train_iters=100_000)

    with pytest.raises(ValueError, match="not divisible by train_bs=32"):
        validate_schedules([0, 100_000], [250_000], train_iters=250_000)

    with pytest.raises(ValueError, match="not divisible by train_bs=32"):
        build_custom_schedules([0, 100_000], [50_000, 100_000], train_iters=100_000)


def test_schedules_reject_ckpt_not_subset_of_eval():
    with pytest.raises(ValueError, match="subset of eval_sched"):
        validate_schedules(
            eval_sched=[0, 100_000, 200_000],
            ckpt_sched=[0, 100_032, 200_000],
            train_iters=200_000,
        )


def test_schedules_require_final_eval_and_ckpt():
    with pytest.raises(ValueError, match="final iteration"):
        validate_schedules(
            eval_sched=[0, 100_000],
            ckpt_sched=[0, 100_000],
            train_iters=200_000,
            require_final=True,
        )
    with pytest.raises(ValueError, match="final iteration"):
        validate_schedules(
            eval_sched=[0, 100_000, 200_000],
            ckpt_sched=[0, 100_000],
            train_iters=200_000,
            require_final=True,
        )


def test_production_schedules_20m_and_64m():
    e20, c20 = build_production_schedules(20_000_000)
    assert len(e20) == 201
    assert e20[0] == 0 and e20[-1] == 20_000_000
    assert set(c20).issubset(set(e20))
    assert all(p % 32 == 0 for p in e20)
    assert all(p % 32 == 0 for p in c20)
    # Dense band 2M..8M step 200k
    for p in range(2_000_000, 8_000_001, 200_000):
        assert p in c20

    e64, c64 = build_production_schedules(64_000_000)
    assert len(e64) == 641
    assert e64[-1] == 64_000_000 and c64[-1] == 64_000_000
    assert set(c64).issubset(set(e64))


def test_branch_schedules():
    e, c = build_branch_schedules(branch_point=4_200_000, train_iters=20_000_000)
    assert e[0] == 4_200_000 and e[-1] == 20_000_000
    assert c[0] == 4_200_000 and c[-1] == 20_000_000
    assert 4_400_000 not in c  # no dense band on branches
    assert 5_000_000 in c
    assert set(c).issubset(set(e))


def test_gpu_safety_factor_applied_exactly_once():
    meas = ProfileMeasurement(
        device_kind="TestGPU",
        deterministic_ops=True,
        instrument=True,
        compile_s=10.0,
        step_median_ms=1.0,
        step_p90_ms=1.2,
        eval_s=2.0,
        ckpt_s=0.5,
        load_s=5.0,
        warmup_steps=500,
        measured_steps=20_000,
    )
    proj = compute_gpu_projection(meas, n_sequences=20_000_000)
    # |E| = 201 (0..20M step 100k), |C| = 21 (1M steps) + 31 (2M..8M step 200k) - 7 (overlap) = 45
    expected_raw = (10.0 + 625_000 * 0.001 + 201 * 2.0 + 45 * 0.5 + 5.0) / 3600.0
    assert proj["eval_count"] == 201
    assert proj["ckpt_count"] == 45
    assert proj["safety_factor"] == pytest.approx(1.2)
    assert proj["raw_gpu_h"] == pytest.approx(expected_raw, rel=1e-9)
    assert proj["projected_gpu_h"] == pytest.approx(expected_raw * 1.2, rel=1e-9)
    assert proj["pilot_eligible"] is True

    # Boundary check at 3.0 GPU-h (no second 1.2x factor)
    meas_border = ProfileMeasurement(
        device_kind="TestGPU",
        deterministic_ops=True,
        instrument=True,
        compile_s=0.0,
        step_median_ms=14.4,  # 625_000 * 0.0144s = 9000s = 2.5 raw GPU-h -> 3.0 projected
        step_p90_ms=15.0,
        eval_s=0.0,
        ckpt_s=0.0,
        load_s=0.0,
        warmup_steps=500,
        measured_steps=20_000,
    )
    proj_border = compute_gpu_projection(meas_border, n_sequences=20_000_000)
    assert proj_border["raw_gpu_h"] == pytest.approx(2.5, rel=1e-9)
    assert proj_border["projected_gpu_h"] == pytest.approx(3.0, rel=1e-9)
    assert proj_border["pilot_eligible"] is True
