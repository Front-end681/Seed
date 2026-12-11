from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable


def build_python312_venv(
    venv_dir: str | Path,
    requirements_file: str | Path,
    uv: str = "uv",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    progress: Callable[[str], None] | None = None,
) -> Path:
    venv_dir = Path(venv_dir)
    requirements_file = Path(requirements_file)
    if not requirements_file.exists():
        raise FileNotFoundError(requirements_file)
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        if progress:
            progress("Installing managed Python 3.12...")
        runner(
            [uv, "python", "install", "3.12"],
            check=True,
            capture_output=False,
            text=True,
        )
        if progress:
            progress(f"Creating Python 3.12 venv at {venv_dir}...")
        runner(
            [uv, "venv", "--python", "3.12", "--clear", str(venv_dir)],
            check=True,
            capture_output=False,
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
        if progress:
            progress(f"Installing Seed-VC requirements from {requirements_file}...")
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
            capture_output=False,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        raise RuntimeError(
            f"Could not install Python 3.12 requirements at {venv_dir}. "
            f"stdout={stdout or ''} stderr={stderr or ''}"
        ) from exc
    if progress:
        progress(f"Python 3.12 venv ready: {python}")
    return python

