from pathlib import Path

from voice_dataset_factory.config import Config
from voice_dataset_factory.stages.anchor import AnchorMetrics, select_anchor


def test_anchor_selection_uses_thresholds(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    rejected = AnchorMetrics(tmp_path / "bad.wav", 10, 20, 0.40, 0.10, 0.10)
    selected = AnchorMetrics(tmp_path / "good.wav", 20, 25, 0.90, 0.05, 0.10)
    assert select_anchor([rejected, selected], config.anchor) == selected

