"""Pinned launcher for the vendored Qwen-Image-Bench Q-Judger."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DATASET_REVISION = "d2493deb153b020cf169c7e3f57d15e4dd697038"
DEFAULT_MODEL = "Qwen/Qwen-Image-Bench"


def official_command(
    *,
    official_root: str | Path,
    input_path: str | Path,
    metadata_path: str | Path,
    model: str = DEFAULT_MODEL,
    python_executable: str = sys.executable,
    max_batch_size: int = 4,
    num_workers: int = 0,
) -> list[str]:
    root = Path(official_root)
    required = (
        root / "judge.py",
        root / "checklists.py",
        root / "score_utils.py",
        root / "backends" / "ms_swift_backend.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Official Q-Judger source is incomplete: {missing}")
    return [
        python_executable,
        str(root / "judge.py"),
        "--input",
        str(input_path),
        "--model",
        model,
        "--local-metadata",
        str(metadata_path),
        "--max-batch-size",
        str(max_batch_size),
        "--num-workers",
        str(num_workers),
    ]


def run_official_qjudger(**kwargs: object) -> subprocess.CompletedProcess[str]:
    command = official_command(**kwargs)
    # PYTHONSAFEPATH=1 suppresses the script directory. Bind the official
    # vendored modules explicitly for this child without changing the judge.
    root = str(Path(kwargs["official_root"]).resolve())
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (root, env.get("PYTHONPATH", "")) if part
    )
    return subprocess.run(command, check=True, text=True, env=env)
