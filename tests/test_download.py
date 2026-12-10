from pathlib import Path

from voice_dataset_factory.download import download_models


def test_download_models_reuses_complete_drive_cache(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_dir = tmp_path / "seed-vc"
    model_dir.mkdir()
    for filename in (
        "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
        "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
    ):
        (model_dir / filename).write_bytes(b"cached")

    def fail_download(*args, **kwargs):
        raise AssertionError("cached model should not be downloaded")

    monkeypatch.setattr(
        "voice_dataset_factory.download._download_huggingface",
        fail_download,
    )
    manifest = download_models(["seed-vc"], tmp_path)
    assert manifest["models"]["seed-vc"]["cache"] == "existing"
    assert (tmp_path / "download_manifest.json").exists()
