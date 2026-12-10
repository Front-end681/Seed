from pathlib import Path

from voice_dataset_factory.config import Config
from voice_dataset_factory.diversity import balance_candidates
from voice_dataset_factory.stages.filter import CandidateMetrics


def test_balance_candidates_prioritizes_underrepresented_register(
    tmp_path: Path,
) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    candidates = [
        CandidateMetrics(
            tmp_path / f"{register}.wav",
            180,
            0.9,
            0,
            4,
            0,
            0,
            0,
            [],
            register,
            0.8,
            human_score=4,
            human_selected=True,
        )
        for register in ("low", "mid", "high")
    ]
    balanced = balance_candidates(candidates, config.filter)
    assert {item.register for item in balanced} == {"low", "mid", "high"}
