"""Canonical evaluation and checkpoint schedules (REPRODUCTION_SPEC §4.5).

Every schedule point must be a multiple of `train_bs` (32), `C <= E` (subset),
and `final = train_iters` is explicitly included in both `E` and `C` when
`require_final=True` so evaluation at the final checkpoint is guaranteed.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple


DEFAULT_BATCH_SIZE = 32
DEFAULT_EVAL_EVERY = 100_000        # 3,125 steps at bs=32
DEFAULT_CKPT_EVERY = 1_000_000      # 31,250 steps at bs=32
DEFAULT_DENSE_BAND_START = 2_000_000
DEFAULT_DENSE_BAND_END = 8_000_000
DEFAULT_DENSE_BAND_STEP = 200_000   # 6,250 steps at bs=32


def validate_schedules(
    eval_sched: Iterable[int],
    ckpt_sched: Iterable[int],
    train_iters: int,
    train_bs: int = DEFAULT_BATCH_SIZE,
    require_final: bool = True,
) -> Tuple[List[int], List[int]]:
    """Validate schedule invariants and return canonical sorted integer lists.

    Invariants enforced:
      - `train_bs > 0`
      - every point `p` in `E` and `C` satisfies `0 <= p <= train_iters` and `p % train_bs == 0`
      - `E` and `C` are strictly increasing (no duplicates)
      - `C` is a subset of `E` (`C <= E`)
      - if `require_final` is True: `train_iters % train_bs == 0`,
        `train_iters in E`, and `train_iters in C`.
    """
    if train_bs <= 0:
        raise ValueError(f"train_bs must be positive, got {train_bs}")
    if train_iters < 0:
        raise ValueError(f"train_iters must be non-negative, got {train_iters}")

    e_list = [int(x) for x in eval_sched]
    c_list = [int(x) for x in ckpt_sched]

    if not e_list:
        raise ValueError("eval_sched (E) must not be empty")
    if not c_list:
        raise ValueError("ckpt_sched (C) must not be empty")

    for name, sched in (("eval_sched", e_list), ("ckpt_sched", c_list)):
        prev = -1
        for p in sched:
            if p <= prev:
                raise ValueError(f"{name} must be strictly increasing, saw {p} after {prev}")
            if p < 0 or p > train_iters:
                raise ValueError(f"{name} point {p} out of range [0, {train_iters}]")
            if p % train_bs != 0:
                raise ValueError(
                    f"{name} point {p} is not divisible by train_bs={train_bs} "
                    f"(remainder {p % train_bs})"
                )
            prev = p

    e_set = set(e_list)
    c_set = set(c_list)
    missing_from_e = sorted(c_set - e_set)
    if missing_from_e:
        raise ValueError(
            f"ckpt_sched must be a subset of eval_sched (C <= E); "
            f"points in C but not E: {missing_from_e[:10]}"
        )

    if require_final:
        if train_iters % train_bs != 0:
            raise ValueError(
                f"train_iters={train_iters} must be divisible by train_bs={train_bs} "
                "to guarantee aligned final evaluation and checkpointing"
            )
        if train_iters not in e_set:
            raise ValueError(
                f"final iteration {train_iters} must be in eval_sched (E) "
                "to guarantee evaluation at the final checkpoint"
            )
        if train_iters not in c_set:
            raise ValueError(
                f"final iteration {train_iters} must be in ckpt_sched (C)"
            )

    return e_list, c_list


def build_production_schedules(
    train_iters: int = 20_000_000,
    train_bs: int = DEFAULT_BATCH_SIZE,
    eval_every: int = DEFAULT_EVAL_EVERY,
    ckpt_every: int = DEFAULT_CKPT_EVERY,
    dense_band: Tuple[int, int, int] | None = (
        DEFAULT_DENSE_BAND_START,
        DEFAULT_DENSE_BAND_END,
        DEFAULT_DENSE_BAND_STEP,
    ),
    include_zero: bool = True,
) -> Tuple[List[int], List[int]]:
    """Build canonical E and C per REPRODUCTION_SPEC §4.5.

    E = {0, eval_every, 2*eval_every, ... <= train_iters} union {train_iters}.
    C = {0 (if include_zero), ckpt_every, ...} union dense_band union {train_iters}.
    """
    if train_iters % train_bs != 0:
        raise ValueError(
            f"train_iters={train_iters} must be divisible by train_bs={train_bs}"
        )
    if eval_every % train_bs != 0:
        raise ValueError(
            f"eval_every={eval_every} must be divisible by train_bs={train_bs}"
        )
    if ckpt_every % train_bs != 0:
        raise ValueError(
            f"ckpt_every={ckpt_every} must be divisible by train_bs={train_bs}"
        )

    e_points = set(range(0 if include_zero else eval_every, train_iters + 1, eval_every))
    e_points.add(train_iters)

    c_points = set(range(0 if include_zero else ckpt_every, train_iters + 1, ckpt_every))
    if dense_band is not None:
        b_start, b_end, b_step = dense_band
        if b_step % train_bs != 0 or b_start % train_bs != 0 or b_end % train_bs != 0:
            raise ValueError(
                f"dense_band {dense_band} points/step must be divisible by train_bs={train_bs}"
            )
        upper = min(b_end, train_iters)
        if b_start <= upper:
            for p in range(b_start, upper + 1, b_step):
                c_points.add(p)
                e_points.add(p)
    c_points.add(train_iters)

    return validate_schedules(
        sorted(e_points),
        sorted(c_points),
        train_iters=train_iters,
        train_bs=train_bs,
        require_final=True,
    )


def build_branch_schedules(
    branch_point: int,
    train_iters: int,
    train_bs: int = DEFAULT_BATCH_SIZE,
    eval_every: int = DEFAULT_EVAL_EVERY,
    ckpt_every: int = DEFAULT_CKPT_EVERY,
) -> Tuple[List[int], List[int]]:
    """Build E and C for a Phase 2 branch run (REPRODUCTION_SPEC §4.5 item 7).

    Keeps schedule E (including branch_point and final) and the 1e6 part of C
    (plus branch_point if needed and final).
    """
    e_list, c_list = build_production_schedules(
        train_iters=train_iters,
        train_bs=train_bs,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        dense_band=None,
    )
    if branch_point % train_bs != 0:
        raise ValueError(f"branch_point={branch_point} must be divisible by {train_bs}")
    e_set = {p for p in e_list if p >= branch_point} | {branch_point, train_iters}
    c_set = {p for p in c_list if p >= branch_point} | {branch_point, train_iters}
    return validate_schedules(
        sorted(e_set),
        sorted(c_set),
        train_iters=train_iters,
        train_bs=train_bs,
        require_final=True,
    )


def build_custom_schedules(
    eval_points: Iterable[int],
    ckpt_points: Iterable[int],
    train_iters: int,
    train_bs: int = DEFAULT_BATCH_SIZE,
    require_final: bool = True,
) -> Tuple[List[int], List[int]]:
    """Validate and return sorted schedules from explicit point sets."""
    e_set = {int(x) for x in eval_points}
    c_set = {int(x) for x in ckpt_points}
    if require_final:
        e_set.add(train_iters)
        c_set.add(train_iters)
    return validate_schedules(
        sorted(e_set),
        sorted(c_set),
        train_iters=train_iters,
        train_bs=train_bs,
        require_final=require_final,
    )
