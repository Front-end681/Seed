from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import atomic_json_write, atomic_write_audio, read_mono
from .state import file_hash


def lock_anchor(
    source_path: str | Path,
    root: str | Path,
    source_kind: str,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, str]:
    root = Path(root)
    anchor_dir = root / "anchor"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(source_path)
    anchor_path = anchor_dir / "anchor.wav"
    audio, sample_rate = read_mono(source_path)
    atomic_write_audio(anchor_path, audio, sample_rate)
    anchor_hash = file_hash(anchor_path)
    lock_metadata = {
        "source": str(source_path),
        "source_kind": source_kind,
        "source_hash": file_hash(source_path),
        "anchor_hash": anchor_hash,
        "reference_policy": "original_anchor_only",
        "similarity_is_measured_not_guaranteed": True,
    }
    if metadata:
        lock_metadata.update(metadata)
    atomic_json_write(anchor_dir / "metadata.json", lock_metadata)
    return anchor_path, anchor_hash


def load_locked_anchor(root: str | Path, anchor_path: str | Path) -> str:
    root = Path(root)
    anchor_path = Path(anchor_path)
    metadata_path = root / "anchor" / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"locked anchor metadata missing: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_hash = metadata.get("anchor_hash")
    if not isinstance(expected_hash, str):
        raise ValueError("locked anchor metadata has no anchor_hash")
    actual_hash = file_hash(anchor_path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            "anchor changed after it was locked; restore the original "
            "anchor or deliberately create a new lock"
        )
    return expected_hash

