from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def atomic_json_write(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True), encoding="utf-8"
    )
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(destination)


def atomic_write_audio(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp.wav")
    sf.write(temporary, np.asarray(audio, dtype=np.float32), sample_rate)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(destination)


def read_mono(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, always_2d=True)
    mono = np.mean(audio, axis=1)
    return mono.astype(np.float32), int(sample_rate)

