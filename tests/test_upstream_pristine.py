"""G0.1a & G0.1b: upstream submodule integrity and spec verification tests."""

import subprocess

from ictn.paths import get_paths
from ictn.verify_upstream import (
    EXPECTED_TOTAL_PARAMS,
    PINNED_REPOS,
    find_license_files,
    inspect_main_architecture,
    inspect_optax_adam_defaults,
)


def test_upstream_submodule_pristine():
    paths = get_paths()
    pinned = PINNED_REPOS["icl-dynamics"]["pinned_sha"]

    head = subprocess.run(
        ["git", "-C", str(paths.upstream_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head == pinned, f"Expected submodule HEAD {pinned}, got {head}"

    status = subprocess.run(
        ["git", "-C", str(paths.upstream_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert status == "", f"Submodule is dirty: {status}"


def test_upstream_no_license_files():
    paths = get_paths()
    assert find_license_files(paths.upstream_dir) == []


def test_main_architecture_param_count_and_shapes():
    arch = inspect_main_architecture()
    assert arch["total_params"] == EXPECTED_TOTAL_PARAMS
    assert arch["matches_spec"] is True


def test_optax_adam_defaults():
    adam = inspect_optax_adam_defaults()
    assert adam["matches_spec"] is True
    assert adam["adam_defaults"] == {
        "b1": 0.9,
        "b2": 0.999,
        "eps": 1e-8,
        "eps_root": 0.0,
    }
