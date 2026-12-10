from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..adapters.speaker import cosine_similarity
from ..config import FilterConfig


@dataclass(frozen=True)
class CandidateMetrics:
    path: Path
    duration_seconds: float
    similarity: float
    pitch_drift_semitones: float
    mos: float
    clipping_ratio: float
    silence_ratio: float
    breath_only_ratio: float
    embedding: list[float]
    register: str
    vowel_consonant_score: float
    pitch_contour_p95_semitones: float = 0.0
    pitch_jump_ratio: float = 0.0
    octave_error_ratio: float = 0.0
    fingerprint: str = ""
    human_score: float = 0.0
    human_selected: bool = False
    artifact_score: float = 0.0


@dataclass(frozen=True)
class FilterResult:
    accepted: list[CandidateMetrics]
    rejected: list[tuple[CandidateMetrics, str]]


def _passes(candidate: CandidateMetrics, config: FilterConfig) -> tuple[bool, str]:
    if (
        candidate.duration_seconds < config.min_clip_seconds
        or candidate.duration_seconds > config.max_clip_seconds
    ):
        return False, "length"
    if candidate.similarity < config.speaker_similarity_threshold:
        return False, "speaker_similarity"
    if abs(candidate.pitch_drift_semitones) > config.pitch_drift_threshold_semitones:
        return False, "pitch_drift"
    if (
        candidate.pitch_contour_p95_semitones
        > config.pitch_contour_p95_threshold_semitones
    ):
        return False, "pitch_contour"
    if candidate.pitch_jump_ratio > config.max_pitch_jump_ratio:
        return False, "pitch_jump"
    if candidate.octave_error_ratio > config.max_octave_error_ratio:
        return False, "octave_error"
    if candidate.mos < config.mos_threshold:
        return False, "mos"
    if candidate.clipping_ratio > config.max_clipping_ratio:
        return False, "clipping"
    if candidate.silence_ratio > config.max_silence_ratio:
        return False, "silence"
    if candidate.breath_only_ratio > config.max_breath_only_ratio:
        return False, "breath_only"
    if candidate.artifact_score > config.max_artifact_score:
        return False, "artifact"
    if config.require_human_audition:
        if not candidate.human_selected:
            return False, "human_not_selected"
        if candidate.human_score < config.min_human_score:
            return False, "human_score"
    return True, ""


def filter_candidates(
    candidates: list[CandidateMetrics], config: FilterConfig
) -> FilterResult:
    accepted: list[CandidateMetrics] = []
    rejected: list[tuple[CandidateMetrics, str]] = []
    embeddings: list[np.ndarray] = []
    fingerprints: list[str] = []
    for candidate in candidates:
        passed, reason = _passes(candidate, config)
        if not passed:
            rejected.append((candidate, reason))
            continue
        duplicate = any(
            cosine_similarity(candidate.embedding, prior.tolist())
            >= config.dedupe_similarity_threshold
            for prior in embeddings
        )
        if duplicate:
            rejected.append((candidate, "duplicate"))
            continue
        if candidate.fingerprint and candidate.fingerprint in fingerprints:
            rejected.append((candidate, "fingerprint_duplicate"))
            continue
        accepted.append(candidate)
        embeddings.append(np.asarray(candidate.embedding, dtype=np.float64))
        if candidate.fingerprint:
            fingerprints.append(candidate.fingerprint)
    return FilterResult(accepted=accepted, rejected=rejected)


def register_minutes(candidates: list[CandidateMetrics]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for candidate in candidates:
        totals[candidate.register] = (
            totals.get(candidate.register, 0.0) + candidate.duration_seconds / 60
        )
    return totals

