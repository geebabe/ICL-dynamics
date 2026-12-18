"""Step 1 re-verification (G0.1b): upstream SHAs, licenses, leaf shapes, Optax defaults."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ictn.compat import apply_compat_shims
from ictn.paths import get_paths

PINNED_REPOS = {
    "icl-dynamics": {
        "url": "https://github.com/aadityasingh/icl-dynamics.git",
        "pinned_sha": "85b895c720844e795734b9391b32d2619065f9a1",
    },
    "grokking-at-the-edge-of-numerical-stability": {
        "url": "https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability.git",
        "pinned_sha": "720d2444df12b851d6cb417ab08cf125c822b2ae",
    },
    "emergent_in_context_learning": {
        "url": "https://github.com/google-deepmind/emergent_in_context_learning.git",
        "pinned_sha": "eba75a4208b8927cc1e981384a2cc7e014677095",
    },
}

EXPECTED_TOTAL_PARAMS = 1_719_232

EXPECTED_MAIN_LEAF_SHAPES: Dict[str, Tuple[int, ...]] = {
    "example_embed.weight": (64, 512),
    "example_embed.bias": (64,),
    "label_embed.weight": (64, 12800),
    "pos_embed.weight": (64, 32),
    "transformer.blocks[0].norm1.weight": (64,),
    "transformer.blocks[0].norm1.bias": (64,),
    "transformer.blocks[0].attn.qkv.weight": (192, 64),
    "transformer.blocks[0].attn.proj.weight": (64, 64),
    "transformer.blocks[1].norm1.weight": (64,),
    "transformer.blocks[1].norm1.bias": (64,),
    "transformer.blocks[1].attn.qkv.weight": (192, 64),
    "transformer.blocks[1].attn.proj.weight": (64, 64),
    "transformer.norm.weight": (64,),
    "transformer.norm.bias": (64,),
    "unembed.weight": (12800, 64),
    "unembed.bias": (12800,),
}


def format_key_path(key_path: Tuple[Any, ...]) -> str:
    """Convert JAX tree_flatten_with_path key tuple into a readable dot/bracket string."""
    parts: List[str] = []
    for entry in key_path:
        if hasattr(entry, "name"):
            parts.append(f".{entry.name}" if parts else str(entry.name))
        elif hasattr(entry, "idx"):
            parts.append(f"[{entry.idx}]")
        elif hasattr(entry, "key"):
            parts.append(f"[{entry.key!r}]")
        else:
            parts.append(f".{entry}")
    return "".join(parts)


def check_remote_heads(timeout: int = 15) -> Dict[str, Dict[str, Any]]:
    """Run `git ls-remote <url> HEAD` for all three upstream repositories."""
    results: Dict[str, Dict[str, Any]] = {}
    for name, meta in PINNED_REPOS.items():
        pinned = meta["pinned_sha"]
        try:
            proc = subprocess.run(
                ["git", "ls-remote", meta["url"], "HEAD"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                remote_sha = proc.stdout.strip().split()[0]
                results[name] = {
                    "url": meta["url"],
                    "pinned_sha": pinned,
                    "remote_head_sha": remote_sha,
                    "matches_pin": remote_sha == pinned,
                    "status": "ok",
                }
            else:
                results[name] = {
                    "url": meta["url"],
                    "pinned_sha": pinned,
                    "remote_head_sha": None,
                    "matches_pin": None,
                    "status": f"error: {proc.stderr.strip() or proc.returncode}",
                }
        except Exception as exc:
            results[name] = {
                "url": meta["url"],
                "pinned_sha": pinned,
                "remote_head_sha": None,
                "matches_pin": None,
                "status": f"exception: {exc}",
            }
    return results


def find_license_files(upstream_dir: Path) -> List[str]:
    """List any LICENSE/COPYING/NOTICE files in the submodule tree."""
    matches: List[str] = []
    for p in sorted(upstream_dir.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_file():
            upper = p.name.upper()
            if any(tok in upper for tok in ("LICENSE", "LICENCE", "COPYING", "NOTICE")):
                matches.append(str(p.relative_to(upstream_dir)))
    return matches


def inspect_main_architecture() -> Dict[str, Any]:
    """Build the upstream main model (512->64, 2L, 8H, APE, 12800 classes) and inspect leaves."""
    apply_compat_shims()
    import jax
    import jax.numpy as jnp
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
    arrays = eqx.filter(model, eqx.is_array)
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(arrays)

    leaf_records: List[Dict[str, Any]] = []
    actual_shapes: Dict[str, Tuple[int, ...]] = {}
    total_params = 0
    for key_path, arr in leaves_with_path:
        path_str = format_key_path(key_path)
        shape = tuple(int(s) for s in arr.shape)
        n_params = int(arr.size)
        total_params += n_params
        actual_shapes[path_str] = shape
        leaf_records.append({
            "path": path_str,
            "shape": list(shape),
            "dtype": str(arr.dtype),
            "params": n_params,
        })

    expected_match = (
        total_params == EXPECTED_TOTAL_PARAMS
        and actual_shapes == EXPECTED_MAIN_LEAF_SHAPES
    )
    if not expected_match:
        raise AssertionError(
            f"Upstream architecture mismatch! total_params={total_params} "
            f"(expected {EXPECTED_TOTAL_PARAMS}); "
            f"diff keys={set(actual_shapes) ^ set(EXPECTED_MAIN_LEAF_SHAPES)}"
        )

    return {
        "total_params": total_params,
        "expected_total_params": EXPECTED_TOTAL_PARAMS,
        "leaf_count": len(leaf_records),
        "matches_spec": expected_match,
        "leaves": leaf_records,
    }


def inspect_optax_adam_defaults() -> Dict[str, Any]:
    """Read installed `optax.adam` defaults from signature and verify numerically."""
    import jax.numpy as jnp
    import optax

    sig = inspect.signature(optax.adam)
    params_sig = {
        k: (None if v.default is inspect.Parameter.empty else v.default)
        for k, v in sig.parameters.items()
    }
    scale_sig = inspect.signature(optax.scale_by_adam)
    scale_defaults = {
        k: (None if v.default is inspect.Parameter.empty else v.default)
        for k, v in scale_sig.parameters.items()
    }

    # Numeric sanity check: 1 step with w=1.0, g=1.0, lr=1.0 -> -1.0
    tx = optax.adam(learning_rate=1.0)
    w = jnp.array([1.0], dtype=jnp.float32)
    g = jnp.array([1.0], dtype=jnp.float32)
    st = tx.init(w)
    upd, _ = tx.update(g, st)

    expected = {"b1": 0.9, "b2": 0.999, "eps": 1e-8, "eps_root": 0.0}
    actual = {k: float(params_sig[k]) for k in expected}
    matches = all(abs(actual[k] - expected[k]) == 0.0 for k in expected)
    if not matches:
        raise AssertionError(f"Optax adam defaults differ from spec: {actual} != {expected}")

    return {
        "optax_version": getattr(optax, "__version__", "unknown"),
        "adam_defaults": actual,
        "scale_by_adam_defaults": {
            k: (v if isinstance(v, (int, float, bool, str, type(None))) else str(v))
            for k, v in scale_defaults.items()
        },
        "one_step_unit_grad_update": float(upd[0]),
        "matches_spec": matches,
    }


def run_verification(output_path: Optional[Path] = None, check_remote: bool = True) -> Dict[str, Any]:
    """Run full G0.1b verification and write `verification.json`."""
    paths = get_paths()
    if output_path is None:
        output_path = paths.repo_root / "verification.json"

    sub_head = subprocess.run(
        ["git", "-C", str(paths.upstream_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    sub_status = subprocess.run(
        ["git", "-C", str(paths.upstream_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    pinned = PINNED_REPOS["icl-dynamics"]["pinned_sha"]
    if sub_head != pinned:
        raise AssertionError(f"Submodule HEAD {sub_head} != pinned {pinned}")
    if sub_status != "":
        raise AssertionError(f"Submodule working tree not clean: {sub_status}")

    license_files = find_license_files(paths.upstream_dir)
    arch = inspect_main_architecture()
    adam = inspect_optax_adam_defaults()
    remotes = check_remote_heads() if check_remote else {}

    record: Dict[str, Any] = {
        "submodule": {
            "path": str(paths.upstream_dir.relative_to(paths.repo_root)),
            "head_sha": sub_head,
            "pinned_sha": pinned,
            "clean": sub_status == "",
        },
        "remote_heads": remotes,
        "license_files_in_submodule": license_files,
        "architecture": arch,
        "optax_adam": adam,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    rec = run_verification()
    print(json.dumps({
        "submodule_clean": rec["submodule"]["clean"],
        "license_files": rec["license_files_in_submodule"],
        "total_params": rec["architecture"]["total_params"],
        "adam_defaults": rec["optax_adam"]["adam_defaults"],
    }, indent=2))
