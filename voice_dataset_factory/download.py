from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

from .model_catalog import MODEL_CATALOG, ModelName, model_size_gib


def _cached_huggingface_files(
    name: ModelName,
    destination: Path,
) -> list[Path] | None:
    asset = MODEL_CATALOG[name]
    model_dir = destination / name
    files = [model_dir / filename for filename in asset.files]
    if files and all(path.is_file() and path.stat().st_size > 0 for path in files):
        return files
    return None


def _download_huggingface(
    name: ModelName,
    destination: Path,
) -> list[Path]:
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Install huggingface_hub to download model checkpoints."
        ) from exc

    asset = MODEL_CATALOG[name]
    model_dir = destination / name
    model_dir.mkdir(parents=True, exist_ok=True)
    cached = (
        _cached_huggingface_files(name, destination)
        if name in {"voxcpm2", "seed-vc", "yingmusic", "ecapa", "wavlm"}
        else None
    )
    if cached is not None:
        return cached
    downloaded: list[Path] = []
    if name in {"voxcpm2", "ecapa", "wavlm"}:
        snapshot_path = Path(
            snapshot_download(
                repo_id=asset.repository,
                revision=asset.revision,
                local_dir=str(model_dir),
            )
        )
        return [snapshot_path]
    for filename in asset.files:
        downloaded.append(
            Path(
                hf_hub_download(
                    repo_id=asset.repository,
                    filename=filename,
                    revision=asset.revision,
                    local_dir=str(model_dir),
                )
            )
        )
    return downloaded


def _download_separator(destination: Path) -> list[Path]:
    asset = MODEL_CATALOG["separator"]
    model_dir = destination / "separator"
    model_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    checksums = (asset.sha256, asset.config_sha256)
    for filename, expected in zip(asset.files, checksums):
        output = model_dir / filename
        url = (
            "https://github.com/nomadkaraoke/python-audio-separator/"
            f"releases/download/{asset.revision}/{filename}"
        )
        if output.exists():
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            if digest == expected:
                downloaded.append(output)
                continue
            output.unlink()
        urllib.request.urlretrieve(url, output)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        if digest != expected:
            output.unlink()
            raise RuntimeError(f"SHA-256 mismatch for {output.name}")
        downloaded.append(output)
    return downloaded


def _download_github_raw(destination: Path) -> list[Path]:
    asset = MODEL_CATALOG["dnsmos"]
    model_dir = destination / "dnsmos"
    model_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    checksums = (asset.sha256, asset.config_sha256)
    for filename, expected in zip(asset.files, checksums):
        output = model_dir / filename
        url = (
            "https://raw.githubusercontent.com/"
            f"{asset.repository}/{asset.revision}/DNSMOS/DNSMOS/{filename}"
        )
        if output.exists():
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            if digest == expected:
                downloaded.append(output)
                continue
            output.unlink()
        urllib.request.urlretrieve(url, output)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        if digest != expected:
            output.unlink()
            raise RuntimeError(f"SHA-256 mismatch for {output.name}")
        downloaded.append(output)
    return downloaded


def download_models(
    names: Iterable[ModelName],
    destination: str | Path,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "destination": str(destination),
        "models": {},
    }
    models = manifest["models"]
    assert isinstance(models, dict)
    for name in names:
        if name not in MODEL_CATALOG:
            raise ValueError(f"unknown model: {name}")
        asset = MODEL_CATALOG[name]
        if progress:
            progress(f"Checking cache for {name}...")
        cached = _cached_huggingface_files(name, destination)
        if cached is not None:
            files = cached
            if progress:
                progress(
                    f"{name}: complete files found in Drive cache; "
                    "skipping download."
                )
        elif name == "separator":
            files = _download_separator(destination)
        elif name == "dnsmos":
            files = _download_github_raw(destination)
        else:
            if progress:
                progress(
                    f"{name}: downloading or resuming "
                    f"{model_size_gib(asset.size_bytes):.2f} GiB..."
                )
            files = _download_huggingface(name, destination)
        models[name] = {
            "repository": asset.repository,
            "revision": asset.revision,
            "license": asset.license,
            "size_bytes": asset.size_bytes,
            "size_gib": round(model_size_gib(asset.size_bytes), 2),
            "files": [str(path) for path in files],
            "cache": "existing" if cached is not None else "downloaded",
        }
        if progress:
            progress(f"{name}: ready ({len(files)} file(s)).")
    manifest_path = destination / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest

