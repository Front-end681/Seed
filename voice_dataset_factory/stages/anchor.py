from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import AnchorConfig


@dataclass(frozen=True)
class AnchorMetrics:
    path: Path
    duration_seconds: float
    snr_db: float
    speaker_consistency: float
    pitch_cv: float
    bleed: float


def rank_anchor_candidates(
    candidates: list[AnchorMetrics], config: AnchorConfig
) -> list[AnchorMetrics]:
    valid = [
        candidate
        for candidate in candidates
        if config.min_seconds <= candidate.duration_seconds <= config.max_seconds
        and candidate.snr_db >= config.min_snr_db
        and candidate.speaker_consistency >= config.min_speaker_consistency
        and candidate.pitch_cv <= config.max_pitch_cv
        and candidate.bleed <= config.max_bleed
    ]
    return sorted(
        valid,
        key=lambda item: (
            item.speaker_consistency
            + item.snr_db / 100
            - item.pitch_cv
            - item.bleed
        ),
        reverse=True,
    )


def select_anchor(
    candidates: list[AnchorMetrics], config: AnchorConfig
) -> AnchorMetrics:
    ranked = rank_anchor_candidates(candidates, config)
    if not ranked:
        raise RuntimeError("no anchor candidate passed the configured thresholds")
    return ranked[0]


def anchor_metadata(
    selected: AnchorMetrics,
    source_clips: list[str | Path],
    model_revision: str,
) -> dict[str, Any]:
    return {
        "anchor": str(selected.path),
        "source_clips": [str(path) for path in source_clips],
        "duration_seconds": selected.duration_seconds,
        "metrics": {
            "snr_db": selected.snr_db,
            "speaker_consistency": selected.speaker_consistency,
            "pitch_cv": selected.pitch_cv,
            "bleed": selected.bleed,
        },
        "model_revision": model_revision,
        "similarity_is_measured_not_guaranteed": True,
    }

