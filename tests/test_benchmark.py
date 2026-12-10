from pathlib import Path

from voice_dataset_factory.benchmark import (
    generate_benchmark_candidates,
)
from voice_dataset_factory.config import Config
from voice_dataset_factory.state import RunState


class FakeAdapter:
    supports_semitone_shifts = True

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


class YingFakeAdapter(FakeAdapter):
    supports_semitone_shifts = False


def test_benchmark_uses_original_anchor_and_zero_shift_for_ying(
    tmp_path: Path,
) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    guide = tmp_path / "guide.wav"
    guide.write_bytes(b"guide")
    anchor = tmp_path / "anchor.wav"
    anchor.write_bytes(b"anchor")
    seed = FakeAdapter()
    ying = YingFakeAdapter()
    generated = generate_benchmark_candidates(
        [guide],
        anchor,
        {"seed-vc": seed, "yingmusic": ying},
        config.generation,
        tmp_path / "benchmark",
        RunState(tmp_path / "root"),
    )
    assert len(generated) == 4
    assert seed.references == [anchor] * 3
    assert ying.references == [anchor]

