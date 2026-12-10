from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import VoiceDesignConfig


@dataclass(frozen=True)
class VoiceCandidate:
    path: Path
    f0_median: float
    f0_range: float
    formant_score: float
    hnr: float
    spectral_tilt: float
    speaking_rate: float


def build_voice_prompt(spec: dict[str, str]) -> str:
    fields = (
        "gender",
        "age",
        "f0_median",
        "f0_range",
        "brightness",
        "warmth",
        "breathiness",
        "rate",
        "texture",
        "dialect",
    )
    missing = [field for field in fields if field not in spec]
    if missing:
        raise ValueError(f"missing VoiceSpec fields: {', '.join(missing)}")
    return ", ".join(f"{field}={spec[field]}" for field in fields)


def rank_voice_candidates(
    candidates: list[VoiceCandidate],
    target_f0_median: float,
    target_f0_range: float,
    config: VoiceDesignConfig,
) -> list[VoiceCandidate]:
    if len(candidates) != config.candidates:
        raise ValueError(
            f"expected {config.candidates} candidates, got {len(candidates)}"
        )

    def score(candidate: VoiceCandidate) -> float:
        f0_error = abs(candidate.f0_median - target_f0_median) / max(
            target_f0_median, 1.0
        )
        range_error = abs(candidate.f0_range - target_f0_range) / max(
            target_f0_range, 1.0
        )
        return (
            candidate.formant_score
            + candidate.hnr / 100
            - candidate.spectral_tilt / 100
            - f0_error
            - range_error
        )

    return sorted(candidates, key=score, reverse=True)

