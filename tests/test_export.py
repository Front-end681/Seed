from pathlib import Path

import numpy as np
import soundfile as sf

from voice_dataset_factory.config import Config
from voice_dataset_factory.stages.export import export_dataset
from voice_dataset_factory.stages.filter import CandidateMetrics


def test_export_writes_mono_40khz_and_report(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    source = tmp_path / "source.wav"
    sf.write(source, np.zeros(8000, dtype=np.float32), 8000)
    candidate = CandidateMetrics(
        source,
        1,
        0.9,
        0.2,
        4,
        0,
        0,
        0,
        [],
        "mid",
        0.8,
    )
    manifest, report = export_dataset(
        [candidate], tmp_path / "export", config.export
    )
    audio, sample_rate = sf.read(tmp_path / "export" / "dataset" / "00000.wav")
    assert sample_rate == 40000
    assert audio.ndim == 1
    assert manifest.exists()
    assert "Similarity is measured" in report.read_text(encoding="utf-8")

