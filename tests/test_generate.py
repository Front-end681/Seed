from pathlib import Path

from voice_dataset_factory.config import Config
from voice_dataset_factory.stages.generate import generate_candidates
from voice_dataset_factory.state import RunState


class FakeConverter:
    def __init__(self) -> None:
        self.references: list[Path] = []

    def convert(
        self,
        guide_path: Path,
        anchor_path: Path,
        semitone_shift: int,
        output_path: Path,
    ) -> Path:
        self.references.append(anchor_path)
        output_path.write_bytes(b"fake")
        return output_path


def test_generation_always_uses_original_anchor(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    guide = tmp_path / "guide.wav"
    guide.write_bytes(b"guide")
    anchor = tmp_path / "anchor.wav"
    anchor.write_bytes(b"anchor")
    adapter = FakeConverter()
    outputs = generate_candidates(
        [guide],
        anchor,
        adapter,
        config.generation,
        tmp_path / "candidates",
        RunState(tmp_path / "root"),
    )
    assert len(outputs) == len(config.generation.semitone_shifts)
    assert adapter.references == [anchor] * len(config.generation.semitone_shifts)


def test_generation_invalidates_candidates_when_anchor_changes(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    guide = tmp_path / "guide.wav"
    guide.write_bytes(b"guide")
    anchor = tmp_path / "anchor.wav"
    anchor.write_bytes(b"anchor-a")
    adapter = FakeConverter()
    state = RunState(tmp_path / "root")
    generate_candidates(
        [guide],
        anchor,
        adapter,
        config.generation,
        tmp_path / "candidates",
        state,
    )
    anchor.write_bytes(b"anchor-b")
    generate_candidates(
        [guide],
        anchor,
        adapter,
        config.generation,
        tmp_path / "candidates",
        state,
    )
    assert adapter.references == [anchor] * (
        len(config.generation.semitone_shifts) * 2
    )

