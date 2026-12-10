import numpy as np

from voice_dataset_factory.anchor_metrics import bleed_score, snr_db


def test_anchor_snr_and_bleed_are_measured() -> None:
    sample_rate = 1000
    active = np.ones(1000, dtype=np.float32)
    silence = np.zeros(1000, dtype=np.float32)
    audio = np.concatenate([silence, active])
    assert snr_db(audio, sample_rate) > 0
    assert bleed_score(active, active, sample_rate) == 1.0
    assert bleed_score(active, np.zeros_like(active), sample_rate) == 1.0
