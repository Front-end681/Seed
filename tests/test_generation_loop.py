from pathlib import Path

from voice_dataset_factory.config import Config
from voice_dataset_factory.generation_loop import generation_loop
from voice_dataset_factory.state import RunState


class FakeAdapter:
    def convert(
        self,
        guide_path: Path,
        anchor_path: Path,
        semitone_shift: int,
        output_path: Path,
    ) -> Path:
        output_path.write_bytes(b"fake")
        return output_path


def test_generation_loop_stops_at_budget(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    guide = tmp_path / "guide.wav"
    guide.write_bytes(b"guide")
    anchor = tmp_path / "anchor.wav"
    anchor.write_bytes(b"anchor")
    result = generation_loop(
        [guide],
        anchor,
        FakeAdapter(),
        config.generation,
        tmp_path / "out",
        RunState(tmp_path / "state"),
        lambda path: 600,
    )
    assert result.outputs
    assert result.minutes_generated >= config.generation.generation_budget_minutes
    assert result.budget_exhausted
