from pathlib import Path

from voice_dataset_factory.state import RunState


def test_state_resume_and_atomic_record(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    output = tmp_path / "output.wav"
    output.write_bytes(b"output")
    state = RunState(tmp_path / "root")
    assert not state.is_complete(output, source)
    state.record(output, source, {"stage": "test"})
    assert state.is_complete(output, source)
    source.write_bytes(b"changed")
    assert not state.is_complete(output, source)
    assert (tmp_path / "root" / "state" / "completed_files.json").exists()


def test_state_requires_original_anchor_metadata(tmp_path: Path) -> None:
    source = tmp_path / "guide.wav"
    source.write_bytes(b"guide")
    output = tmp_path / "candidate.wav"
    output.write_bytes(b"candidate")
    state = RunState(tmp_path / "root")
    state.record(
        output,
        source,
        {"anchor_hash": "anchor-a", "reference_policy": "original_anchor_only"},
    )
    assert state.is_complete(
        output,
        source,
        {"anchor_hash": "anchor-a", "reference_policy": "original_anchor_only"},
    )
    assert not state.is_complete(
        output,
        source,
        {"anchor_hash": "anchor-b", "reference_policy": "original_anchor_only"},
    )

