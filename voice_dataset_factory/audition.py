from __future__ import annotations

import csv
from pathlib import Path

from .benchmark import BenchmarkCandidate


def write_audition_manifest(
    candidates: list[BenchmarkCandidate],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "path",
        "model",
        "semitone_shift",
        "similarity",
        "pitch_drift_semitones",
        "mos",
        "naturalness_score",
        "artifact_score",
        "human_score",
        "human_selected",
        "notes",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow(
                {
                    "path": str(candidate.path),
                    "model": candidate.model,
                    "semitone_shift": candidate.semitone_shift,
                    "similarity": candidate.metrics.similarity,
                    "pitch_drift_semitones": (
                        candidate.metrics.pitch_drift_semitones
                    ),
                    "mos": candidate.metrics.mos,
                    "naturalness_score": candidate.naturalness_score,
                    "artifact_score": candidate.artifact_score,
                    "human_score": "",
                    "human_selected": "",
                    "notes": "",
                }
            )
    return output_path


def read_human_selections(path: str | Path) -> list[str]:
    selected: list[str] = []
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("human_selected", "").strip().lower() in {"1", "true", "yes"}:
                selected.append(row["path"])
    return selected
