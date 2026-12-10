from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .adapters.base import VoiceConversionAdapter
from .config import GenerationConfig
from .state import RunState, file_hash
from .stages.filter import CandidateMetrics


@dataclass(frozen=True)
class BenchmarkCandidate:
    model: str
    path: Path
    semitone_shift: int
    metrics: CandidateMetrics
    artifact_score: float
    naturalness_score: float


def benchmark_score(
    candidate: BenchmarkCandidate,
    similarity_weight: float,
    naturalness_weight: float,
    pitch_weight: float,
    artifact_weight: float,
    pitch_threshold: float,
) -> float:
    pitch_score = max(
        0.0,
        1.0 - abs(candidate.metrics.pitch_drift_semitones) / pitch_threshold,
    )
    naturalness = max(0.0, min(candidate.naturalness_score / 5.0, 1.0))
    artifact = max(0.0, min(1.0 - candidate.artifact_score, 1.0))
    return (
        similarity_weight * candidate.metrics.similarity
        + naturalness_weight * naturalness
        + pitch_weight * pitch_score
        + artifact_weight * artifact
    )


def rank_benchmark_candidates(
    candidates: list[BenchmarkCandidate],
    weights: dict[str, float],
    pitch_threshold: float,
) -> list[BenchmarkCandidate]:
    return sorted(
        candidates,
        key=lambda item: benchmark_score(
            item,
            similarity_weight=weights["similarity"],
            naturalness_weight=weights["naturalness"],
            pitch_weight=weights["pitch"],
            artifact_weight=weights["artifact"],
            pitch_threshold=pitch_threshold,
        ),
        reverse=True,
    )


def generate_benchmark_candidates(
    guide_paths: list[str | Path],
    anchor_path: str | Path,
    adapters: dict[str, VoiceConversionAdapter],
    config: GenerationConfig,
    output_dir: str | Path,
    state: RunState,
) -> list[tuple[str, Path]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[tuple[str, Path]] = []
    anchor_hash = file_hash(anchor_path)
    for model_name, adapter in adapters.items():
        shifts = (
            (0,)
            if getattr(adapter, "supports_semitone_shifts", True) is False
            else config.semitone_shifts
        )
        for guide in guide_paths:
            guide_path = Path(guide)
            for shift in shifts:
                output = output_dir / (
                    f"{model_name}_{guide_path.stem}_shift{shift:+d}.wav"
                )
                if state.is_complete(
                    output,
                    guide_path,
                    {
                        "anchor_hash": anchor_hash,
                        "reference_policy": "original_anchor_only",
                    },
                ):
                    generated.append((model_name, output))
                    continue
                adapter.convert(guide_path, anchor_path, shift, output)
                if not output.exists():
                    raise RuntimeError(
                        f"{model_name} did not create benchmark output {output}"
                    )
                state.record(
                    output,
                    guide_path,
                    {
                        "anchor": str(anchor_path),
                        "anchor_hash": anchor_hash,
                        "reference_policy": "original_anchor_only",
                        "model": model_name,
                        "semitone_shift": shift,
                        "benchmark": True,
                    },
                )
                generated.append((model_name, output))
    return generated


def evaluate_benchmark_candidates(
    generated: list[tuple[str, Path]],
    evaluator: Callable[[str, Path], BenchmarkCandidate],
) -> list[BenchmarkCandidate]:
    return [evaluator(model, path) for model, path in generated]

