from pathlib import Path

import numpy as np
import soundfile as sf

from voice_dataset_factory.anchor_lock import load_locked_anchor, lock_anchor


def test_lock_anchor_uses_original_hash(tmp_path: Path) -> None:
    source = tmp_path / "designed.wav"
    sf.write(source, np.zeros(8000, dtype=np.float32), 8000)
    anchor, anchor_hash = lock_anchor(
        source,
        tmp_path / "root",
        source_kind="designed_voice",
    )
    assert anchor.exists()
    assert load_locked_anchor(tmp_path / "root", anchor) == anchor_hash
    sf.write(anchor, np.ones(8000, dtype=np.float32), 8000)
    try:
        load_locked_anchor(tmp_path / "root", anchor)
    except RuntimeError as exc:
        assert "anchor changed" in str(exc)
    else:
        raise AssertionError("changed anchor was accepted")
