from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable


def build_python312_venv(
    venv_dir: str | Path,
    requirements_file: str | Path,
    uv: str = "uv",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Path:
    venv_dir = Path(venv_dir)
    requirements_file = Path(requirements_file)
    if not requirements_file.exists():
        raise FileNotFoundError(requirements_file)
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        runner(
            [uv, "python", "install", "3.12"],
            check=True,
            capture_output=True,
            text=True,
        )
        runner(
            [uv, "venv", "--python", "3.12", "--clear", str(venv_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        raise RuntimeError(
            f"Could not create Python 3.12 venv at {venv_dir}. "
            f"stdout={stdout or ''} stderr={stderr or ''}"
        ) from exc
    python = venv_dir / "bin" / "python"
    try:
        runner(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "-r",
                str(requirements_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        raise RuntimeError(
            f"Could not install Python 3.12 requirements at {venv_dir}. "
            f"stdout={stdout or ''} stderr={stderr or ''}"
        ) from exc
    return python

