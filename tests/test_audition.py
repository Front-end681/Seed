from pathlib import Path

from voice_dataset_factory.audition import (
    read_human_selections,
    write_audition_manifest,
)
from voice_dataset_factory.benchmark import BenchmarkCandidate
from voice_dataset_factory.stages.filter import CandidateMetrics


def test_audition_manifest_records_human_selection(tmp_path: Path) -> None:
    candidate = BenchmarkCandidate(
        model="seed-vc",
        path=tmp_path / "candidate.wav",
        semitone_shift=0,
        metrics=CandidateMetrics(
            path=tmp_path / "candidate.wav",
            duration_seconds=5,
            similarity=0.9,
            pitch_drift_semitones=0.2,
            mos=4,
            clipping_ratio=0,
            silence_ratio=0,
            breath_only_ratio=0,
            embedding=[],
            register="mid",
            vowel_consonant_score=0.8,
        ),
        artifact_score=0.1,
        naturalness_score=4.2,
    )
    output = write_audition_manifest([candidate], tmp_path / "audition.csv")
    text = output.read_text(encoding="utf-8")
    assert "human_selected" in text
    assert read_human_selections(output) == []

