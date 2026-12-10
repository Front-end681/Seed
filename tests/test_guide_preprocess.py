from pathlib import Path

import numpy as np
import soundfile as sf

from voice_dataset_factory.config import Config
from voice_dataset_factory.guide_preprocess import prepare_guide_clips


def test_prepare_guide_clips_splits_and_checks_snr(tmp_path: Path) -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    source = tmp_path / "guide.wav"
    sample_rate = 16000
    audio = np.concatenate(
        [
            np.zeros(sample_rate),
            np.ones(sample_rate * 8, dtype=np.float32) * 0.1,
        ]
    )
    sf.write(source, audio, sample_rate)
    clips = prepare_guide_clips(source, tmp_path / "clips", config.preprocess)
    assert clips
    assert all(clip.duration_seconds >= config.preprocess.min_clip_seconds for clip in clips)
