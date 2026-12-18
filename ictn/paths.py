"""Environment-driven path resolution for local CPU vs. Colab + Google Drive."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved workspace, data, embeddings, and run directories."""

    repo_root: Path
    upstream_dir: Path
    work_root: Path
    drive_root: Path | None
    data_dir: Path
    embeddings_dir: Path
    local_embeddings_dir: Path
    runs_dir: Path
    drive_runs_dir: Path | None

    def ensure_dirs(self) -> None:
        """Create local working directories if they do not exist."""
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.local_embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        if self.drive_runs_dir is not None:
            self.drive_runs_dir.mkdir(parents=True, exist_ok=True)


def get_paths() -> ProjectPaths:
    """Resolve paths from environment variables with sensible local/Colab defaults.

    Environment variables:
      ICTN_WORK_ROOT: base directory for local data/runs (default: `<repo_root>`)
      ICTN_DRIVE_ROOT: Google Drive project root on Colab (e.g. `/content/drive/MyDrive/ICL-Transience-NLM`)
      ICTN_DATA_DIR: raw Omniglot download directory
      ICTN_EMBEDDINGS_DIR: persistent embeddings directory (Drive on Colab, local otherwise)
      ICTN_LOCAL_EMBEDDINGS_DIR: fast local disk embeddings directory (`/content/embeddings` on Colab)
      ICTN_RUNS_DIR: base directory for training runs
    """
    repo_root = Path(__file__).resolve().parent.parent
    upstream_dir = repo_root / "upstream" / "icl-dynamics"

    default_colab_drive = Path("/content/drive/MyDrive/ICL-Transience-NLM")
    env_drive = os.environ.get("ICTN_DRIVE_ROOT")
    if env_drive:
        drive_root: Path | None = Path(env_drive)
    elif Path("/content/drive/MyDrive").exists():
        drive_root = default_colab_drive
    else:
        drive_root = None

    if "ICTN_WORK_ROOT" in os.environ:
        work_root = Path(os.environ["ICTN_WORK_ROOT"])
    elif Path("/content").exists() and drive_root is not None:
        work_root = Path("/content/ictn_work")
    else:
        work_root = repo_root

    data_dir = Path(os.environ.get("ICTN_DATA_DIR", str(work_root / "data")))

    if "ICTN_EMBEDDINGS_DIR" in os.environ:
        embeddings_dir = Path(os.environ["ICTN_EMBEDDINGS_DIR"])
    elif drive_root is not None:
        embeddings_dir = drive_root / "embeddings"
    else:
        embeddings_dir = work_root / "embeddings"

    local_embeddings_dir = Path(
        os.environ.get("ICTN_LOCAL_EMBEDDINGS_DIR", str(work_root / "embeddings"))
    )

    if "ICTN_RUNS_DIR" in os.environ:
        runs_dir = Path(os.environ["ICTN_RUNS_DIR"])
    elif drive_root is not None:
        runs_dir = drive_root / "runs"
    else:
        runs_dir = work_root / "runs"

    drive_runs_dir = (drive_root / "runs") if drive_root is not None else None

    return ProjectPaths(
        repo_root=repo_root,
        upstream_dir=upstream_dir,
        work_root=work_root,
        drive_root=drive_root,
        data_dir=data_dir,
        embeddings_dir=embeddings_dir,
        local_embeddings_dir=local_embeddings_dir,
        runs_dir=runs_dir,
        drive_runs_dir=drive_runs_dir,
    )
