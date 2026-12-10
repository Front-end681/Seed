from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .io import atomic_json_write


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RunState:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.state_dir = self.root / "state"
        self.completed_path = self.state_dir / "completed_files.json"
        self.stage_path = self.state_dir / "stage_state.json"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.completed = self._load(self.completed_path)
        self.stage = self._load(self.stage_path)

    @staticmethod
    def _load(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid state JSON: {path}") from exc

    def is_complete(
        self,
        output: str | Path,
        input_path: str | Path,
        expected_metadata: dict[str, Any] | None = None,
    ) -> bool:
        output_key = str(Path(output))
        entry = self.completed.get(output_key)
        metadata = entry.get("metadata", {}) if entry else {}
        metadata_matches = all(
            metadata.get(key) == value
            for key, value in (expected_metadata or {}).items()
        )
        return bool(
            entry
            and Path(output).exists()
            and entry.get("input_hash") == file_hash(input_path)
            and entry.get("output_hash") == file_hash(output)
            and metadata_matches
        )

    def record(
        self,
        output: str | Path,
        input_path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        output_path = Path(output)
        if not output_path.exists():
            raise FileNotFoundError(output_path)
        self.completed[str(output_path)] = {
            "input_hash": file_hash(input_path),
            "output_hash": file_hash(output_path),
            "metadata": metadata or {},
        }
        atomic_json_write(self.completed_path, self.completed)

    def set_stage(self, name: str, value: Any) -> None:
        self.stage[name] = value
        atomic_json_write(self.stage_path, self.stage)

