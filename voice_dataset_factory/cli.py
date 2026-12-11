from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Annotated

import typer
import yaml
import soundfile as sf

from .adapters.seed_vc import SeedVCAdapter
from .adapters.yingmusic import YingMusicAdapter
from .adapters.voxcpm import VoxCPM2Adapter
from .anchor_lock import load_locked_anchor, lock_anchor
from .audition import write_audition_manifest
from .audition_gate import apply_human_audition
from .benchmark import (
    BenchmarkCandidate,
    generate_benchmark_candidates,
)
from .config import Config
from .generation_loop import generation_loop
from .guide_preprocess import prepare_guide_clips
from .diversity import balance_candidates
from .logging import configure_logging
from .download import download_models
from .stages.anchor import AnchorMetrics, select_anchor
from .stages.export import export_dataset
from .stages.filter import CandidateMetrics, filter_candidates
from .stages.generate import generate_candidates
from .stages.voice_design import build_voice_prompt
from .state import RunState

app = typer.Typer(add_completion=False)


@app.command()
def download(
    destination: Annotated[Path, typer.Option("--destination")],
    models: Annotated[
        str,
        typer.Option(
            "--models",
            help="Comma-separated: voxcpm2,seed-vc,yingmusic,ecapa,wavlm,separator,dnsmos",
        ),
    ],
) -> None:
    """Download pinned model files without running model inference."""
    names = [name.strip() for name in models.split(",") if name.strip()]
    typer.echo(f"Model cache: {destination}")
    manifest = download_models(
        names,
        destination,
        progress=typer.echo,
    )
    typer.echo(f"Manifest: {destination / 'download_manifest.json'}")
    typer.echo(json.dumps(manifest, indent=2, sort_keys=True))


@app.command()
def anchor(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    config_path: Annotated[Path, typer.Option("--config")],
    metrics_json: Annotated[Path, typer.Option("--metrics-json")],
) -> None:
    """Select a locked anchor from precomputed candidate metrics."""
    config = Config.load(config_path)
    logger = configure_logging(root)
    raw = json.loads(metrics_json.read_text(encoding="utf-8"))
    candidates = [
        AnchorMetrics(
            path=Path(item["path"]),
            duration_seconds=float(item["duration_seconds"]),
            snr_db=float(item["snr_db"]),
            speaker_consistency=float(item["speaker_consistency"]),
            pitch_cv=float(item["pitch_cv"]),
            bleed=float(item["bleed"]),
        )
        for item in raw
    ]
    selected = select_anchor(candidates, config.anchor)
    anchor_path, anchor_hash = lock_anchor(
        selected.path,
        root,
        source_kind="existing_voice",
        metadata={
            "selected_metrics": {
                "duration_seconds": selected.duration_seconds,
                "snr_db": selected.snr_db,
                "speaker_consistency": selected.speaker_consistency,
                "pitch_cv": selected.pitch_cv,
                "bleed": selected.bleed,
            },
            "model_revision": config.models.separator_revision,
        },
    )
    state = RunState(root)
    state.record(
        anchor_path,
        selected.path,
        {"anchor_hash": anchor_hash, "source_kind": "existing_voice"},
    )
    logger.info("selected anchor %s", anchor_path)


@app.command()
def design(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    config_path: Annotated[Path, typer.Option("--config")],
    spec_yaml: Annotated[Path, typer.Option("--spec")],
    model_dir: Annotated[
        Path | None,
        typer.Option("--model-dir"),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device"),
    ] = "cuda",
) -> None:
    """Generate 16 VoxCPM2 voice-design candidates."""
    config = Config.load(config_path)
    logger = configure_logging(root)
    spec = yaml.safe_load(spec_yaml.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise typer.BadParameter("VoiceSpec YAML must be a mapping")
    prompt = build_voice_prompt({key: str(value) for key, value in spec.items()})
    output_dir = root / "voice_design" / "candidates"
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter = VoxCPM2Adapter(
        revision=config.models.voxcpm2_revision,
        model_dir=model_dir,
        device=device,
    )
    rows = []
    for index in range(config.voice_design.candidates):
        output = output_dir / f"candidate_{index:02d}.wav"
        adapter.design(prompt, config.seed + index, output)
        rows.append({"file": str(output), "seed": config.seed + index})
    manifest = root / "voice_design" / "candidate_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["file", "seed"])
        writer.writeheader()
        writer.writerows(rows)
    logger.info("generated %d voice-design candidates", len(rows))


@app.command("select-design")
def select_design(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    candidate: Annotated[Path, typer.Option("--candidate")],
) -> None:
    """Audition and lock one VoxCPM2 design candidate as the target anchor."""
    logger = configure_logging(root)
    anchor_path, anchor_hash = lock_anchor(
        candidate,
        root,
        source_kind="designed_voice",
        metadata={
            "candidate": str(candidate),
            "audition_selected": True,
        },
    )
    state = RunState(root)
    state.record(
        anchor_path,
        candidate,
        {"anchor_hash": anchor_hash, "source_kind": "designed_voice"},
    )
    logger.info("locked designed anchor %s", anchor_path)


@app.command()
def generate(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    config_path: Annotated[Path, typer.Option("--config")],
    guide_dir: Annotated[Path, typer.Option("--guide-dir")],
    anchor_path: Annotated[Path, typer.Option("--anchor")],
    seed_vc_repo: Annotated[Path, typer.Option("--seed-vc-repo")],
) -> None:
    """Generate Seed-VC singing candidates."""
    config = Config.load(config_path)
    logger = configure_logging(root)
    load_locked_anchor(root, anchor_path)
    adapter = SeedVCAdapter(
        repo_dir=seed_vc_repo,
        checkpoint=config.generation.seed_vc_checkpoint,
        config=config.generation.seed_vc_config,
        diffusion_steps=config.generation.diffusion_steps,
        inference_cfg_rate=config.generation.inference_cfg_rate,
    )
    guides = sorted(path for path in guide_dir.iterdir() if path.suffix.lower() == ".wav")
    prepared_guides = []
    for guide in guides:
        prepared_guides.extend(
            clip.path
            for clip in prepare_guide_clips(
                guide,
                root / "generation" / "guide_clips",
                config.preprocess,
            )
        )
    state = RunState(root)
    loop_result = generation_loop(
        prepared_guides,
        anchor_path,
        adapter,
        config.generation,
        root / "generation" / "candidates",
        state,
        lambda path: sf.info(path).duration,
    )
    logger.info(
        "generated or resumed %d candidates; %.2f minutes; budget exhausted=%s",
        len(loop_result.outputs),
        loop_result.minutes_generated,
        loop_result.budget_exhausted,
    )


@app.command()
def benchmark(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    config_path: Annotated[Path, typer.Option("--config")],
    guide_dir: Annotated[Path, typer.Option("--guide-dir")],
    anchor_path: Annotated[Path, typer.Option("--anchor")],
    seed_vc_repo: Annotated[Path, typer.Option("--seed-vc-repo")],
    yingmusic_repo: Annotated[
        Path | None,
        typer.Option("--yingmusic-repo"),
    ] = None,
    yingmusic_checkpoint: Annotated[
        Path | None,
        typer.Option("--yingmusic-checkpoint"),
    ] = None,
    yingmusic_config: Annotated[
        Path | None,
        typer.Option("--yingmusic-config"),
    ] = None,
) -> None:
    """Generate a resumable Seed-VC vs YingMusic benchmark."""
    config = Config.load(config_path)
    logger = configure_logging(root)
    load_locked_anchor(root, anchor_path)
    adapters = {
        "seed-vc": SeedVCAdapter(
            repo_dir=seed_vc_repo,
            checkpoint=config.generation.seed_vc_checkpoint or None,
            config=config.generation.seed_vc_config or None,
            diffusion_steps=config.generation.diffusion_steps,
            inference_cfg_rate=config.generation.inference_cfg_rate,
        )
    }
    if yingmusic_repo is not None:
        if yingmusic_checkpoint is None or yingmusic_config is None:
            raise typer.BadParameter(
                "--yingmusic-checkpoint and --yingmusic-config are required "
                "when --yingmusic-repo is provided"
            )
        adapters["yingmusic"] = YingMusicAdapter(
            repo_dir=yingmusic_repo,
            checkpoint=yingmusic_checkpoint,
            config=yingmusic_config,
        )
    guides = sorted(path for path in guide_dir.iterdir() if path.suffix.lower() == ".wav")
    generated = generate_benchmark_candidates(
        guides,
        anchor_path,
        adapters,
        config.generation,
        root / "benchmark" / "candidates",
        RunState(root),
    )
    output = root / "benchmark" / "outputs.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "path"])
        writer.writerows((model, path) for model, path in generated)
    logger.info("generated or resumed %d benchmark outputs", len(generated))


@app.command()
def audition(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    metrics_csv: Annotated[Path, typer.Option("--metrics-csv")],
) -> None:
    """Create a human audition manifest from benchmark metrics."""
    candidates: list[BenchmarkCandidate] = []
    with metrics_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            candidates.append(
                BenchmarkCandidate(
                    model=row["model"],
                    path=Path(row["path"]),
                    semitone_shift=int(row["semitone_shift"]),
                    metrics=CandidateMetrics(
                        path=Path(row["path"]),
                        duration_seconds=float(row["duration_seconds"]),
                        similarity=float(row["similarity"]),
                        pitch_drift_semitones=float(
                            row["pitch_drift_semitones"]
                        ),
                        mos=float(row["mos"]),
                        clipping_ratio=float(row["clipping_ratio"]),
                        silence_ratio=float(row["silence_ratio"]),
                        breath_only_ratio=float(row["breath_only_ratio"]),
                        embedding=[],
                        register=row.get("register", "mid"),
                        vowel_consonant_score=float(
                            row.get("vowel_consonant_score", "0")
                        ),
                    ),
                    artifact_score=float(row.get("artifact_score", "0")),
                    naturalness_score=float(row.get("naturalness_score", "0")),
                )
            )
    output = root / "benchmark" / "audition.csv"
    write_audition_manifest(candidates, output)
    typer.echo(str(output))


@app.command()
def filter(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    config_path: Annotated[Path, typer.Option("--config")],
    metrics_csv: Annotated[Path, typer.Option("--metrics-csv")],
    audition_csv: Annotated[
        Path | None,
        typer.Option("--audition-csv"),
    ] = None,
) -> None:
    """Filter precomputed candidate metrics."""
    config = Config.load(config_path)
    logger = configure_logging(root)
    candidates: list[CandidateMetrics] = []
    with metrics_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            candidates.append(
                CandidateMetrics(
                    path=Path(row["path"]),
                    duration_seconds=float(row["duration_seconds"]),
                    similarity=float(row["similarity"]),
                    pitch_drift_semitones=float(row["pitch_drift_semitones"]),
                    mos=float(row["mos"]),
                    clipping_ratio=float(row["clipping_ratio"]),
                    silence_ratio=float(row["silence_ratio"]),
                    breath_only_ratio=float(row["breath_only_ratio"]),
                    embedding=[
                        float(value)
                        for value in row.get("embedding", "").split("|")
                        if value
                    ],
                    register=row.get("register", "mid"),
                    vowel_consonant_score=float(
                        row.get("vowel_consonant_score", "0")
                    ),
                    pitch_contour_p95_semitones=float(
                        row.get("pitch_contour_p95_semitones", "0")
                    ),
                    pitch_jump_ratio=float(row.get("pitch_jump_ratio", "0")),
                    octave_error_ratio=float(row.get("octave_error_ratio", "0")),
                    fingerprint=row.get("fingerprint", ""),
                    human_score=float(row.get("human_score", "0")),
                    human_selected=row.get("human_selected", "").lower()
                    in {"1", "true", "yes"},
                    artifact_score=float(row.get("artifact_score", "0")),
                )
            )
    if audition_csv is not None:
        candidates = apply_human_audition(candidates, audition_csv)
    result = filter_candidates(candidates, config.filter)
    balanced = balance_candidates(result.accepted, config.filter)
    output_dir = root / "filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "accepted.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "path",
                "register",
                "duration_seconds",
                "similarity",
                "pitch_drift_semitones",
                "pitch_contour_p95_semitones",
                "pitch_jump_ratio",
                "octave_error_ratio",
                "mos",
                "clipping_ratio",
                "silence_ratio",
                "breath_only_ratio",
                "artifact_score",
                "vowel_consonant_score",
                "human_score",
                "human_selected",
                "fingerprint",
            ]
        )
        writer.writerows(
            (
                item.path,
                item.register,
                item.duration_seconds,
                item.similarity,
                item.pitch_drift_semitones,
                item.pitch_contour_p95_semitones,
                item.pitch_jump_ratio,
                item.octave_error_ratio,
                item.mos,
                item.clipping_ratio,
                item.silence_ratio,
                item.breath_only_ratio,
                item.artifact_score,
                item.vowel_consonant_score,
                item.human_score,
                item.human_selected,
                item.fingerprint,
            )
            for item in balanced
        )
    with (output_dir / "rejected.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "reason"])
        writer.writerows((item.path, reason) for item, reason in result.rejected)
    logger.info(
        "accepted %d; balanced %d; rejected %d",
        len(result.accepted),
        len(balanced),
        len(result.rejected),
    )


@app.command()
def export(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
    config_path: Annotated[Path, typer.Option("--config")],
    accepted_csv: Annotated[Path, typer.Option("--accepted-csv")],
    rejected_csv: Annotated[
        Path | None,
        typer.Option("--rejected-csv"),
    ] = None,
) -> None:
    """Export mono 40 kHz dataset files and report."""
    config = Config.load(config_path)
    logger = configure_logging(root)
    candidates: list[CandidateMetrics] = []
    with accepted_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            candidates.append(
                CandidateMetrics(
                    path=Path(row["path"]),
                    duration_seconds=float(row["duration_seconds"]),
                    similarity=float(row.get("similarity", "0")),
                    pitch_drift_semitones=float(
                        row.get("pitch_drift_semitones", "0")
                    ),
                    mos=float(row.get("mos", "0")),
                    clipping_ratio=float(row.get("clipping_ratio", "0")),
                    silence_ratio=float(row.get("silence_ratio", "0")),
                    breath_only_ratio=float(
                        row.get("breath_only_ratio", "0")
                    ),
                    embedding=[],
                    register=row.get("register", "mid"),
                    vowel_consonant_score=float(
                        row.get("vowel_consonant_score", "0")
                    ),
                    pitch_contour_p95_semitones=float(
                        row.get("pitch_contour_p95_semitones", "0")
                    ),
                    pitch_jump_ratio=float(row.get("pitch_jump_ratio", "0")),
                    octave_error_ratio=float(
                        row.get("octave_error_ratio", "0")
                    ),
                    fingerprint=row.get("fingerprint", ""),
                    human_score=float(row.get("human_score", "0")),
                    human_selected=row.get("human_selected", "").lower()
                    in {"1", "true", "yes"},
                    artifact_score=float(row.get("artifact_score", "0")),
                )
            )
    rejected: list[tuple[CandidateMetrics, str]] = []
    if rejected_csv is not None and rejected_csv.exists():
        with rejected_csv.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                rejected.append(
                    (
                        CandidateMetrics(
                            path=Path(row["path"]),
                            duration_seconds=0,
                            similarity=0,
                            pitch_drift_semitones=0,
                            mos=0,
                            clipping_ratio=0,
                            silence_ratio=0,
                            breath_only_ratio=0,
                            embedding=[],
                            register="mid",
                            vowel_consonant_score=0,
                        ),
                        row["reason"],
                    )
                )
    manifest, report = export_dataset(
        candidates,
        root / "export",
        config.export,
        rejected=rejected,
    )
    logger.info("exported manifest %s and report %s", manifest, report)


@app.command()
def status(
    root: Annotated[Path, typer.Option("--root", envvar="VOICE_FACTORY_ROOT")],
) -> None:
    """Print completed-file state."""
    state = RunState(root)
    typer.echo(json.dumps(state.completed, indent=2, sort_keys=True))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
