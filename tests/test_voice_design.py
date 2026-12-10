from pathlib import Path

from voice_dataset_factory.config import Config
from voice_dataset_factory.stages.voice_design import (
    VoiceCandidate,
    build_voice_prompt,
    rank_voice_candidates,
)


def test_voice_prompt_and_ranking(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    spec = {
        "gender": "female",
        "age": "young",
        "f0_median": "220",
        "f0_range": "120",
        "brightness": "bright",
        "warmth": "warm",
        "breathiness": "low",
        "rate": "medium",
        "texture": "smooth",
        "dialect": "Egyptian Arabic",
    }
    assert "dialect=Egyptian Arabic" in build_voice_prompt(spec)
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    candidates = [
        VoiceCandidate(tmp_path / f"{index}.wav", 220, 120, 0.9, 20, 0.1, 4)
        for index in range(config.voice_design.candidates)
    ]
    ranked = rank_voice_candidates(candidates, 220, 120, config.voice_design)
    assert ranked[0].f0_median == 220

