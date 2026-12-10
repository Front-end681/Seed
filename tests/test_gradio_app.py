from pathlib import Path

import pytest

from voice_dataset_factory.gradio_app import VoiceFactoryUI, create_app


def test_gradio_app_creates_blocks(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    app = create_app(
        root=tmp_path / "root",
        config_path=Path(__file__).parents[1] / "config.yaml",
        seed_vc_repo=tmp_path / "seed-vc",
        model_root=tmp_path / "models",
        svc_python="python",
        device="cpu",
    )
    assert app.__class__.__name__ == "Blocks"


def test_save_audition_updates_candidate(tmp_path: Path) -> None:
    ui = VoiceFactoryUI(
        root=tmp_path / "root",
        config_path=Path(__file__).parents[1] / "config.yaml",
        seed_vc_repo=tmp_path / "seed-vc",
        model_root=tmp_path / "models",
        svc_python="python",
        device="cpu",
    )
    audition = tmp_path / "root" / "generation" / "audition.csv"
    audition.parent.mkdir(parents=True, exist_ok=True)
    audition.write_text(
        "path,human_score,human_selected\n"
        "/tmp/candidate.wav,0,false\n",
        encoding="utf-8",
    )
    status = ui.save_audition("/tmp/candidate.wav", 4.5, True)
    assert "Saved" in status
    assert "4.5" in audition.read_text(encoding="utf-8")


def test_save_audition_creates_csv_before_filter(tmp_path: Path) -> None:
    ui = VoiceFactoryUI(
        root=tmp_path / "root",
        config_path=Path(__file__).parents[1] / "config.yaml",
        seed_vc_repo=tmp_path / "seed-vc",
        model_root=tmp_path / "models",
        svc_python="python",
        device="cpu",
    )
    audition = tmp_path / "root" / "generation" / "audition.csv"
    status = ui.save_audition("/tmp/candidate.wav", 4.0, True)
    assert "Saved" in status
    assert audition.exists()
    assert "human_selected" in audition.read_text(encoding="utf-8")
