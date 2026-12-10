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
    runner([uv, "python", "install", "3.12"], check=True)
    runner(
        [uv, "venv", "--python", "3.12", "--allow-existing", str(venv_dir)],
        check=True,
    )
    python = venv_dir / "bin" / "python"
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
    )
    return python

