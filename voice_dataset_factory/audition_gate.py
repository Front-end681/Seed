from __future__ import annotations

import csv
from pathlib import Path

from .stages.filter import CandidateMetrics


def apply_human_audition(
    candidates: list[CandidateMetrics],
    audition_csv: str | Path,
) -> list[CandidateMetrics]:
    scores: dict[str, tuple[float, bool]] = {}
    with Path(audition_csv).open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            score = float(row.get("human_score", "0") or 0)
            selected = row.get("human_selected", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }
            scores[row["path"]] = (score, selected)
    updated: list[CandidateMetrics] = []
    for candidate in candidates:
        human_score, human_selected = scores.get(
            str(candidate.path),
            (0.0, False),
        )
        updated.append(
            CandidateMetrics(
                path=candidate.path,
                duration_seconds=candidate.duration_seconds,
                similarity=candidate.similarity,
                pitch_drift_semitones=candidate.pitch_drift_semitones,
                mos=candidate.mos,
                clipping_ratio=candidate.clipping_ratio,
                silence_ratio=candidate.silence_ratio,
                breath_only_ratio=candidate.breath_only_ratio,
                embedding=candidate.embedding,
                register=candidate.register,
                vowel_consonant_score=candidate.vowel_consonant_score,
                pitch_contour_p95_semitones=candidate.pitch_contour_p95_semitones,
                pitch_jump_ratio=candidate.pitch_jump_ratio,
                octave_error_ratio=candidate.octave_error_ratio,
                fingerprint=candidate.fingerprint,
                human_score=human_score,
                human_selected=human_selected,
                artifact_score=candidate.artifact_score,
            )
        )
    return updated

