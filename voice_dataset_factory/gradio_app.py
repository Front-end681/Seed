from __future__ import annotations

import csv
import importlib
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from .adapters.quality import DNSMOSAdapter
from .adapters.seed_vc import SeedVCAdapter
from .adapters.speaker import ECAPAAdapter
from .adapters.voxcpm import VoxCPM2Adapter
from .anchor_lock import lock_anchor
from .audition_gate import apply_human_audition
from .benchmark import BenchmarkCandidate
from .config import Config
from .generation_loop import generation_loop
from .guide_preprocess import prepare_guide_clips
from .metrics import compute_candidate_metrics
from .state import RunState
from .stages.export import export_dataset
from .stages.filter import CandidateMetrics, filter_candidates
from .stages.voice_design import build_voice_prompt
from .diversity import balance_candidates


class VoiceFactoryUI:
    def __init__(
        self,
        root: str | Path,
        config_path: str | Path,
        seed_vc_repo: str | Path,
        model_root: str | Path,
        svc_python: str,
        device: str = "cuda",
    ):
        self.root = Path(root)
        self.config_path = Path(config_path)
        self.seed_vc_repo = Path(seed_vc_repo)
        self.model_root = Path(model_root)
        self.svc_python = svc_python
        self.device = device
        self.config = Config.load(self.config_path)
        self.root.mkdir(parents=True, exist_ok=True)

    def lock_uploaded_anchor(
        self,
        anchor_file: str | Path | None,
        source_kind: str,
    ) -> tuple[str, str]:
        if anchor_file is None:
            return "Upload a target anchor WAV.", ""
        anchor_path, anchor_hash = lock_anchor(
            anchor_file,
            self.root,
            source_kind=source_kind,
        )
        speaker = ECAPAAdapter(
            savedir=self.model_root / "ecapa",
            device=self.device,
        )
        embedding = speaker.embedding(anchor_path)
        np.save(self.root / "anchor" / "anchor_embedding.npy", embedding)
        return (
            f"Locked {source_kind} anchor.\nSHA-256: {anchor_hash}",
            str(anchor_path),
        )

    def generate_voice_design(
        self,
        spec_yaml: str,
    ) -> tuple[str, list[str], str]:
        spec = yaml.safe_load(spec_yaml)
        if not isinstance(spec, dict):
            return "VoiceSpec YAML must be a mapping.", [], ""
        prompt = build_voice_prompt({key: str(value) for key, value in spec.items()})
        adapter = VoxCPM2Adapter(
            revision=self.config.models.voxcpm2_revision,
            model_dir=self.model_root / "voxcpm2",
            device=self.device,
        )
        output_dir = self.root / "voice_design" / "candidates"
        output_dir.mkdir(parents=True, exist_ok=True)
        candidates: list[str] = []
        for index in range(self.config.voice_design.candidates):
            output = output_dir / f"candidate_{index:02d}.wav"
            adapter.design(prompt, self.config.seed + index, output)
            candidates.append(str(output))
        manifest = self.root / "voice_design" / "candidate_manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["file", "seed"])
            writer.writeheader()
            writer.writerows(
                {"file": path, "seed": self.config.seed + index}
                for index, path in enumerate(candidates)
            )
        return (
            f"Generated {len(candidates)} candidates.",
            candidates,
            candidates[0] if candidates else "",
        )

    def lock_designed_candidate(self, candidate: str) -> tuple[str, str]:
        if not candidate:
            return "Select a voice-design candidate.", ""
        return self.lock_uploaded_anchor(candidate, "designed_voice")

    def run_singing(
        self,
        guide_files: list[str | Path] | None,
        semitone_text: str,
        generation_passes: int,
    ) -> tuple[str, list[str], str]:
        if not guide_files:
            return "Upload one or more guide singing WAV files.", [], ""
        anchor_path = self.root / "anchor" / "anchor.wav"
        if not anchor_path.exists():
            return "Lock a target anchor first.", [], ""
        try:
            shifts = tuple(
                int(value.strip())
                for value in semitone_text.split(",")
                if value.strip()
            )
        except ValueError:
            return "Semitone shifts must be comma-separated integers.", [], ""
        if not shifts:
            return "Enter at least one semitone shift.", [], ""
        guide_dir = self.root / "inputs" / "guides"
        guide_dir.mkdir(parents=True, exist_ok=True)
        guide_sources: list[Path] = []
        for uploaded in guide_files:
            source = Path(str(uploaded))
            destination = guide_dir / source.name
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            guide_sources.append(destination)
        guide_clips: list[Path] = []
        for source in guide_sources:
            guide_clips.extend(
                clip.path
                for clip in prepare_guide_clips(
                    source,
                    self.root / "generation" / "guide_clips",
                    self.config.preprocess,
                )
            )
        if not guide_clips:
            return "No guide clips passed preprocessing.", [], ""
        generation_config = replace(
            self.config.generation,
            semitone_shifts=shifts,
            generation_passes=max(int(generation_passes), 1),
        )
        adapter = SeedVCAdapter(
            repo_dir=self.seed_vc_repo,
            checkpoint=self.model_root / "seed-vc"
            / "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
            config=self.model_root / "seed-vc"
            / "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
            diffusion_steps=generation_config.diffusion_steps,
            inference_cfg_rate=generation_config.inference_cfg_rate,
            python=self.svc_python,
        )
        result = generation_loop(
            guide_clips,
            anchor_path,
            adapter,
            generation_config,
            self.root / "generation" / "candidates",
            RunState(self.root),
            lambda path: sf.info(path).duration,
        )
        generated_csv = self.root / "generation" / "generated.csv"
        generated_csv.parent.mkdir(parents=True, exist_ok=True)
        with generated_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["model", "path"])
            writer.writerows(("seed-vc", path) for path in result.outputs)
        candidates = [str(path) for path in result.outputs]
        return (
            f"Generated {len(candidates)} candidates ({result.minutes_generated:.2f} minutes). "
            f"Budget exhausted: {result.budget_exhausted}",
            candidates,
            candidates[0] if candidates else "",
        )

    def save_audition(
        self,
        candidate: str,
        human_score: float,
        human_selected: bool,
    ) -> str:
        if not candidate:
            return "Select a candidate."
        audition_csv = self.root / "generation" / "audition.csv"
        if not audition_csv.exists():
            fields = [
                "path",
                "model",
                "semitone_shift",
                "similarity",
                "pitch_drift_semitones",
                "mos",
                "naturalness_score",
                "artifact_score",
                "human_score",
                "human_selected",
                "notes",
            ]
            rows = [
                {
                    "path": candidate,
                    "model": "seed-vc",
                    "semitone_shift": "0",
                    "similarity": "",
                    "pitch_drift_semitones": "",
                    "mos": "",
                    "naturalness_score": "",
                    "artifact_score": "",
                    "human_score": str(human_score),
                    "human_selected": "true" if human_selected else "false",
                    "notes": "",
                }
            ]
        else:
            rows = []
            with audition_csv.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames or []
                rows = list(reader)
        changed = False
        for row in rows:
            if row["path"] == candidate:
                row["human_score"] = str(human_score)
                row["human_selected"] = "true" if human_selected else "false"
                changed = True
                break
        if not audition_csv.exists() and rows:
            changed = True
        if not changed:
            return "Candidate not found in audition.csv."
        audition_csv.parent.mkdir(parents=True, exist_ok=True)
        with audition_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return f"Saved audition score {human_score} for {candidate}"

    def filter_and_export(self) -> tuple[str, str, str]:
        generated_csv = self.root / "generation" / "generated.csv"
        audition_csv = self.root / "generation" / "audition.csv"
        anchor_embedding_path = self.root / "anchor" / "anchor_embedding.npy"
        if not generated_csv.exists():
            return "Run singing generation first.", "", ""
        if not anchor_embedding_path.exists():
            return "Lock a target anchor first.", "", ""
        anchor_embedding = np.load(anchor_embedding_path).tolist()
        speaker = ECAPAAdapter(
            savedir=self.model_root / "ecapa",
            device=self.device,
        )
        quality = DNSMOSAdapter(model_dir=self.model_root / "dnsmos")
        generated: list[tuple[str, Path]] = []
        with generated_csv.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                generated.append((row["model"], Path(row["path"])))
        guides = sorted(
            path
            for path in (self.root / "generation" / "guide_clips").rglob("*.wav")
        )
        metrics: list[CandidateMetrics] = []
        benchmark: list[BenchmarkCandidate] = []
        for model, path in generated:
            guide = next(
                (item for item in guides if item.stem in path.stem),
                None,
            )
            if guide is None:
                continue
            candidate_metrics = compute_candidate_metrics(
                path,
                guide,
                anchor_embedding,
                speaker,
                quality,
            )
            artifact = max(
                candidate_metrics.clipping_ratio,
                candidate_metrics.silence_ratio,
                candidate_metrics.breath_only_ratio,
                candidate_metrics.artifact_score,
            )
            semitone = int(path.stem.rsplit("shift", 1)[1]) if "shift" in path.stem else 0
            benchmark.append(
                BenchmarkCandidate(
                    model=model,
                    path=path,
                    semitone_shift=semitone,
                    metrics=candidate_metrics,
                    artifact_score=artifact,
                    naturalness_score=candidate_metrics.mos,
                )
            )
            metrics.append(candidate_metrics)
        if not benchmark:
            return "No candidates were measurable.", "", ""
        from .audition import write_audition_manifest

        if not audition_csv.exists():
            write_audition_manifest(benchmark, audition_csv)
        if audition_csv.exists():
            metrics = apply_human_audition(metrics, audition_csv)
        result = filter_candidates(metrics, self.config.filter)
        balanced = balance_candidates(result.accepted, self.config.filter)
        manifest, report = export_dataset(
            balanced,
            self.root / "export",
            self.config.export,
            rejected=result.rejected,
        )
        report_text = report.read_text(encoding="utf-8")
        return (
            f"Accepted {len(balanced)} of {len(metrics)} candidates.",
            str(manifest),
            report_text,
        )


def create_app(
    root: str | Path,
    config_path: str | Path,
    seed_vc_repo: str | Path,
    model_root: str | Path,
    svc_python: str,
    device: str = "cuda",
):
    gr = importlib.import_module("gradio")
    ui = VoiceFactoryUI(
        root=root,
        config_path=config_path,
        seed_vc_repo=seed_vc_repo,
        model_root=model_root,
        svc_python=svc_python,
        device=device,
    )
    with gr.Blocks(title="Voice Dataset Factory") as demo:
        gr.Markdown(
            "# Voice Dataset Factory\n"
            "Create a singing dataset in one target timbre. "
            "The original target anchor is always reused."
        )
        with gr.Tab("Target anchor"):
            with gr.Row():
                anchor_file = gr.File(label="Target anchor WAV")
                source_kind = gr.Dropdown(
                    ["designed_voice", "existing_voice"],
                    value="designed_voice",
                    label="Anchor source",
                )
            lock_button = gr.Button("Lock target anchor")
            anchor_status = gr.Textbox(label="Status")
            anchor_output = gr.Textbox(label="Locked anchor path")
            lock_button.click(
                ui.lock_uploaded_anchor,
                inputs=[anchor_file, source_kind],
                outputs=[anchor_status, anchor_output],
            )
            spec_yaml = gr.Textbox(
                label="VoiceSpec YAML",
                lines=12,
                value=(
                    "gender: female\n"
                    "age: young adult\n"
                    "f0_median: 220 Hz\n"
                    "f0_range: 170-310 Hz\n"
                    "brightness: bright\n"
                    "warmth: warm\n"
                    "breathiness: low\n"
                    "rate: natural Egyptian conversational rate\n"
                    "texture: smooth with light vocal texture\n"
                    "dialect: Egyptian Arabic\n"
                ),
            )
            design_button = gr.Button("Generate 16 voice-design candidates")
            design_status = gr.Textbox(label="Design status")
            design_candidates = gr.State([])
            design_dropdown = gr.Dropdown(
                choices=[],
                label="Voice-design candidate",
            )
            design_audio = gr.Audio(label="Candidate preview")
            design_button.click(
                ui.generate_voice_design,
                inputs=[spec_yaml],
                outputs=[design_status, design_candidates, design_audio],
            )
            design_candidates.change(
                lambda candidates: gr.update(choices=candidates),
                inputs=[design_candidates],
                outputs=[design_dropdown],
            )
            lock_design_button = gr.Button("Lock selected design candidate")
            lock_design_button.click(
                ui.lock_designed_candidate,
                inputs=[design_dropdown],
                outputs=[anchor_status, anchor_output],
            )
        with gr.Tab("Singing generation"):
            guides = gr.File(
                file_count="multiple",
                label="Real guide singing WAV files",
            )
            semitone_shifts = gr.Textbox(
                label="Semitone shifts",
                value="-4,0,4",
            )
            generation_passes = gr.Number(
                label="Generation passes",
                value=2,
                precision=0,
            )
            generate_button = gr.Button("Generate singing candidates")
            generation_status = gr.Textbox(label="Generation status")
            generated_candidates = gr.State([])
            candidate_audio = gr.Audio(label="Generated candidate")
            generate_button.click(
                ui.run_singing,
                inputs=[guides, semitone_shifts, generation_passes],
                outputs=[
                    generation_status,
                    generated_candidates,
                    candidate_audio,
                ],
            )
        with gr.Tab("Audition and export"):
            candidate_dropdown = gr.Dropdown(
                choices=[],
                label="Candidate",
            )
            generated_candidates.change(
                lambda candidates: gr.update(choices=candidates),
                inputs=[generated_candidates],
                outputs=[candidate_dropdown],
            )
            audition_audio = gr.Audio(label="Audition")
            candidate_dropdown.change(
                lambda path: path,
                inputs=[candidate_dropdown],
                outputs=[audition_audio],
            )
            human_score = gr.Slider(
                minimum=1,
                maximum=5,
                value=3.5,
                step=0.1,
                label="Human quality score",
            )
            human_selected = gr.Checkbox(
                label="Selected for dataset",
                value=False,
            )
            save_audition_button = gr.Button("Save audition")
            audition_status = gr.Textbox(label="Audition status")
            save_audition_button.click(
                ui.save_audition,
                inputs=[candidate_dropdown, human_score, human_selected],
                outputs=[audition_status],
            )
            filter_button = gr.Button("Filter, balance and export")
            filter_status = gr.Textbox(label="Filter status")
            manifest_output = gr.File(label="manifest.csv")
            report_output = gr.Textbox(label="Report", lines=18)
            filter_button.click(
                ui.filter_and_export,
                outputs=[filter_status, manifest_output, report_output],
            )
    return demo


def launch(
    root: str | Path,
    config_path: str | Path,
    seed_vc_repo: str | Path,
    model_root: str | Path,
    svc_python: str,
    device: str = "cuda",
    share: bool = True,
):
    demo = create_app(
        root=root,
        config_path=config_path,
        seed_vc_repo=seed_vc_repo,
        model_root=model_root,
        svc_python=svc_python,
        device=device,
    )
    demo.launch(share=share)


def main() -> None:
    root = os.environ.get(
        "VOICE_FACTORY_ROOT",
        "/content/drive/MyDrive/VoiceFactory",
    )
    config_path = os.environ.get(
        "VOICE_FACTORY_CONFIG",
        "/content/drive/MyDrive/VoiceFactory/config.yaml",
    )
    seed_vc_repo = os.environ.get(
        "VOICE_FACTORY_SEED_VC_REPO",
        "/content/seed-vc",
    )
    model_root = os.environ.get(
        "VOICE_FACTORY_MODEL_ROOT",
        "/content/drive/MyDrive/VoiceFactory/models",
    )
    svc_python = os.environ.get(
        "VOICE_FACTORY_SVC_PYTHON",
        "python",
    )
    device = os.environ.get("VOICE_FACTORY_DEVICE", "cuda")
    launch(
        root=root,
        config_path=config_path,
        seed_vc_repo=seed_vc_repo,
        model_root=model_root,
        svc_python=svc_python,
        device=device,
        share=True,
    )

