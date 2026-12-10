from pathlib import Path

from voice_dataset_factory.config import Config
from voice_dataset_factory.stages.filter import CandidateMetrics, filter_candidates


def test_filter_rejects_bad_metrics_and_duplicates(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    good = CandidateMetrics(
        tmp_path / "good.wav",
        5,
        0.90,
        0.2,
        4,
        0,
        0.1,
        0.1,
        [1, 0],
        "mid",
        0.8,
        human_score=4.0,
        human_selected=True,
    )
    duplicate = CandidateMetrics(
        tmp_path / "duplicate.wav",
        5,
        0.90,
        0.2,
        4,
        0,
        0.1,
        0.1,
        [1, 0],
        "mid",
        0.8,
        human_score=4.0,
        human_selected=True,
    )
    bad = CandidateMetrics(
        tmp_path / "bad.wav",
        5,
        0.1,
        0.2,
        4,
        0,
        0.1,
        0.1,
        [0, 1],
        "low",
        0.8,
        human_score=4.0,
        human_selected=True,
    )
    result = filter_candidates([good, duplicate, bad], config.filter)
    assert result.accepted == [good]
    assert [reason for _, reason in result.rejected] == [
        "duplicate",
        "speaker_similarity",
    ]

