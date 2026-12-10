from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True)
class AnchorConfig:
    min_seconds: float
    max_seconds: float
    min_snr_db: float
    min_speaker_consistency: float
    max_pitch_cv: float
    max_bleed: float


@dataclass(frozen=True)
class VoiceDesignConfig:
    candidates: int
    text: str


@dataclass(frozen=True)
class GenerationConfig:
    target_minutes: float
    minimum_minutes: float
    maximum_minutes: float
    generation_budget_minutes: float
    min_clip_seconds: float
    max_clip_seconds: float
    semitone_shifts: tuple[int, ...]
    diffusion_steps: int
    inference_cfg_rate: float
    generation_passes: int
    guide_overlap_seconds: float
    seed_vc_checkpoint: str
    seed_vc_config: str


@dataclass(frozen=True)
class FilterConfig:
    min_clip_seconds: float
    max_clip_seconds: float
    speaker_similarity_threshold: float
    speaker_backend: str
    quality_backend: str
    pitch_drift_threshold_semitones: float
    pitch_contour_p95_threshold_semitones: float
    max_pitch_jump_ratio: float
    max_octave_error_ratio: float
    mos_threshold: float
    max_clipping_ratio: float
    max_silence_ratio: float
    max_breath_only_ratio: float
    max_artifact_score: float
    dedupe_similarity_threshold: float
    fingerprint_similarity_threshold: float
    require_human_audition: bool
    min_human_score: float
    diversity_target_minutes_per_register: float
    diversity_target_vowel_consonant: float


@dataclass(frozen=True)
class PreprocessConfig:
    target_clip_seconds: float
    min_clip_seconds: float
    max_clip_seconds: float
    overlap_seconds: float
    top_db: float
    min_snr_db: float
    max_silence_ratio: float


@dataclass(frozen=True)
class ExportConfig:
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class ModelConfig:
    separator_model: str
    separator_revision: str
    separator_sha256: str
    seed_vc_revision: str
    seed_vc_code_revision: str
    voxcpm2_revision: str
    voxcpm2_code_revision: str
    voxcpm_package_version: str
    yingmusic_revision: str
    yingmusic_code_revision: str
    ecapa_revision: str
    wavlm_revision: str
    utmos_revision: str
    dnsmos_revision: str


@dataclass(frozen=True)
class BenchmarkConfig:
    similarity_weight: float
    naturalness_weight: float
    pitch_weight: float
    artifact_weight: float
    pitch_threshold_semitones: float


@dataclass(frozen=True)
class WorkflowConfig:
    guide_source: str
    target_anchor: str
    reference_policy: str


@dataclass(frozen=True)
class Config:
    seed: int
    anchor: AnchorConfig
    voice_design: VoiceDesignConfig
    generation: GenerationConfig
    filter: FilterConfig
    export: ExportConfig
    models: ModelConfig
    benchmark: BenchmarkConfig
    workflow: WorkflowConfig
    preprocess: PreprocessConfig

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with Path(path).open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
        if not isinstance(raw, dict):
            raise ValueError("config root must be a mapping")
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "Config":
        try:
            anchor = raw["anchor"]
            voice_design = raw["voice_design"]
            generation = raw["generation"]
            filter_config = raw["filter"]
            export = raw["export"]
            models = raw["models"]
            benchmark = raw["benchmark"]
            workflow = raw["workflow"]
            preprocess = raw["preprocess"]
            shifts = generation["semitone_shifts"]
            if not isinstance(shifts, list) or not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in shifts
            ):
                raise ValueError("generation.semitone_shifts must be integers")
            config = cls(
                seed=_integer(raw["seed"], "seed"),
                anchor=AnchorConfig(
                    min_seconds=_number(anchor["min_seconds"], "anchor.min_seconds"),
                    max_seconds=_number(anchor["max_seconds"], "anchor.max_seconds"),
                    min_snr_db=_number(anchor["min_snr_db"], "anchor.min_snr_db"),
                    min_speaker_consistency=_number(
                        anchor["min_speaker_consistency"],
                        "anchor.min_speaker_consistency",
                    ),
                    max_pitch_cv=_number(anchor["max_pitch_cv"], "anchor.max_pitch_cv"),
                    max_bleed=_number(anchor["max_bleed"], "anchor.max_bleed"),
                ),
                voice_design=VoiceDesignConfig(
                    candidates=_integer(
                        voice_design["candidates"], "voice_design.candidates"
                    ),
                    text=_string(voice_design["text"], "voice_design.text"),
                ),
                generation=GenerationConfig(
                    target_minutes=_number(
                        generation["target_minutes"], "generation.target_minutes"
                    ),
                    minimum_minutes=_number(
                        generation["minimum_minutes"], "generation.minimum_minutes"
                    ),
                    maximum_minutes=_number(
                        generation["maximum_minutes"], "generation.maximum_minutes"
                    ),
                    generation_budget_minutes=_number(
                        generation["generation_budget_minutes"],
                        "generation.generation_budget_minutes",
                    ),
                    min_clip_seconds=_number(
                        generation["min_clip_seconds"],
                        "generation.min_clip_seconds",
                    ),
                    max_clip_seconds=_number(
                        generation["max_clip_seconds"],
                        "generation.max_clip_seconds",
                    ),
                    semitone_shifts=tuple(shifts),
                    diffusion_steps=_integer(
                        generation["diffusion_steps"], "generation.diffusion_steps"
                    ),
                    inference_cfg_rate=_number(
                        generation["inference_cfg_rate"],
                        "generation.inference_cfg_rate",
                    ),
                    generation_passes=_integer(
                        generation["generation_passes"],
                        "generation.generation_passes",
                    ),
                    guide_overlap_seconds=_number(
                        generation["guide_overlap_seconds"],
                        "generation.guide_overlap_seconds",
                    ),
                    seed_vc_checkpoint=_string(
                        generation["seed_vc_checkpoint"],
                        "generation.seed_vc_checkpoint",
                    ),
                    seed_vc_config=_string(
                        generation["seed_vc_config"], "generation.seed_vc_config"
                    ),
                ),
                filter=FilterConfig(
                    min_clip_seconds=_number(
                        filter_config["min_clip_seconds"],
                        "filter.min_clip_seconds",
                    ),
                    max_clip_seconds=_number(
                        filter_config["max_clip_seconds"],
                        "filter.max_clip_seconds",
                    ),
                    speaker_similarity_threshold=_number(
                        filter_config["speaker_similarity_threshold"],
                        "filter.speaker_similarity_threshold",
                    ),
                    speaker_backend=_string(
                        filter_config["speaker_backend"], "filter.speaker_backend"
                    ),
                    quality_backend=_string(
                        filter_config["quality_backend"],
                        "filter.quality_backend",
                    ),
                    pitch_drift_threshold_semitones=_number(
                        filter_config["pitch_drift_threshold_semitones"],
                        "filter.pitch_drift_threshold_semitones",
                    ),
                    pitch_contour_p95_threshold_semitones=_number(
                        filter_config["pitch_contour_p95_threshold_semitones"],
                        "filter.pitch_contour_p95_threshold_semitones",
                    ),
                    max_pitch_jump_ratio=_number(
                        filter_config["max_pitch_jump_ratio"],
                        "filter.max_pitch_jump_ratio",
                    ),
                    max_octave_error_ratio=_number(
                        filter_config["max_octave_error_ratio"],
                        "filter.max_octave_error_ratio",
                    ),
                    mos_threshold=_number(
                        filter_config["mos_threshold"], "filter.mos_threshold"
                    ),
                    max_clipping_ratio=_number(
                        filter_config["max_clipping_ratio"],
                        "filter.max_clipping_ratio",
                    ),
                    max_silence_ratio=_number(
                        filter_config["max_silence_ratio"],
                        "filter.max_silence_ratio",
                    ),
                    max_breath_only_ratio=_number(
                        filter_config["max_breath_only_ratio"],
                        "filter.max_breath_only_ratio",
                    ),
                    max_artifact_score=_number(
                        filter_config["max_artifact_score"],
                        "filter.max_artifact_score",
                    ),
                    dedupe_similarity_threshold=_number(
                        filter_config["dedupe_similarity_threshold"],
                        "filter.dedupe_similarity_threshold",
                    ),
                    fingerprint_similarity_threshold=_number(
                        filter_config["fingerprint_similarity_threshold"],
                        "filter.fingerprint_similarity_threshold",
                    ),
                    require_human_audition=_boolean(
                        filter_config["require_human_audition"],
                        "filter.require_human_audition",
                    ),
                    min_human_score=_number(
                        filter_config["min_human_score"],
                        "filter.min_human_score",
                    ),
                    diversity_target_minutes_per_register=_number(
                        filter_config["diversity_target_minutes_per_register"],
                        "filter.diversity_target_minutes_per_register",
                    ),
                    diversity_target_vowel_consonant=_number(
                        filter_config["diversity_target_vowel_consonant"],
                        "filter.diversity_target_vowel_consonant",
                    ),
                ),
                export=ExportConfig(
                    sample_rate=_integer(
                        export["sample_rate"], "export.sample_rate"
                    ),
                    channels=_integer(export["channels"], "export.channels"),
                ),
                models=ModelConfig(
                    separator_model=_string(
                        models["separator_model"], "models.separator_model"
                    ),
                    separator_revision=_string(
                        models["separator_revision"], "models.separator_revision"
                    ),
                    separator_sha256=_string(
                        models["separator_sha256"], "models.separator_sha256"
                    ),
                    seed_vc_revision=_string(
                        models["seed_vc_revision"], "models.seed_vc_revision"
                    ),
                    seed_vc_code_revision=_string(
                        models["seed_vc_code_revision"],
                        "models.seed_vc_code_revision",
                    ),
                    voxcpm2_revision=_string(
                        models["voxcpm2_revision"], "models.voxcpm2_revision"
                    ),
                    voxcpm2_code_revision=_string(
                        models["voxcpm2_code_revision"],
                        "models.voxcpm2_code_revision",
                    ),
                    voxcpm_package_version=_string(
                        models["voxcpm_package_version"],
                        "models.voxcpm_package_version",
                    ),
                    yingmusic_revision=_string(
                        models["yingmusic_revision"],
                        "models.yingmusic_revision",
                    ),
                    yingmusic_code_revision=_string(
                        models["yingmusic_code_revision"],
                        "models.yingmusic_code_revision",
                    ),
                    ecapa_revision=_string(
                        models["ecapa_revision"], "models.ecapa_revision"
                    ),
                    wavlm_revision=_string(
                        models["wavlm_revision"], "models.wavlm_revision"
                    ),
                    utmos_revision=_string(
                        models["utmos_revision"], "models.utmos_revision"
                    ),
                    dnsmos_revision=_string(
                        models["dnsmos_revision"], "models.dnsmos_revision"
                    ),
                ),
                benchmark=BenchmarkConfig(
                    similarity_weight=_number(
                        benchmark["similarity_weight"],
                        "benchmark.similarity_weight",
                    ),
                    naturalness_weight=_number(
                        benchmark["naturalness_weight"],
                        "benchmark.naturalness_weight",
                    ),
                    pitch_weight=_number(
                        benchmark["pitch_weight"], "benchmark.pitch_weight"
                    ),
                    artifact_weight=_number(
                        benchmark["artifact_weight"], "benchmark.artifact_weight"
                    ),
                    pitch_threshold_semitones=_number(
                        benchmark["pitch_threshold_semitones"],
                        "benchmark.pitch_threshold_semitones",
                    ),
                ),
                workflow=WorkflowConfig(
                    guide_source=_string(
                        workflow["guide_source"], "workflow.guide_source"
                    ),
                    target_anchor=_string(
                        workflow["target_anchor"], "workflow.target_anchor"
                    ),
                    reference_policy=_string(
                        workflow["reference_policy"],
                        "workflow.reference_policy",
                    ),
                ),
                preprocess=PreprocessConfig(
                    target_clip_seconds=_number(
                        preprocess["target_clip_seconds"],
                        "preprocess.target_clip_seconds",
                    ),
                    min_clip_seconds=_number(
                        preprocess["min_clip_seconds"],
                        "preprocess.min_clip_seconds",
                    ),
                    max_clip_seconds=_number(
                        preprocess["max_clip_seconds"],
                        "preprocess.max_clip_seconds",
                    ),
                    overlap_seconds=_number(
                        preprocess["overlap_seconds"],
                        "preprocess.overlap_seconds",
                    ),
                    top_db=_number(preprocess["top_db"], "preprocess.top_db"),
                    min_snr_db=_number(
                        preprocess["min_snr_db"], "preprocess.min_snr_db"
                    ),
                    max_silence_ratio=_number(
                        preprocess["max_silence_ratio"],
                        "preprocess.max_silence_ratio",
                    ),
                ),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc.args[0]}") from exc
        config.validate()
        return config

    def validate(self) -> None:
        if self.anchor.min_seconds <= 0 or self.anchor.max_seconds < self.anchor.min_seconds:
            raise ValueError("anchor seconds range is invalid")
        if self.generation.minimum_minutes <= 0:
            raise ValueError("minimum_minutes must be positive")
        if self.generation.target_minutes < self.generation.minimum_minutes:
            raise ValueError("target_minutes is below minimum_minutes")
        if self.generation.maximum_minutes < self.generation.target_minutes:
            raise ValueError("maximum_minutes is below target_minutes")
        if self.generation.min_clip_seconds <= 0:
            raise ValueError("min_clip_seconds must be positive")
        if self.generation.generation_passes <= 0:
            raise ValueError("generation_passes must be positive")
        if self.generation.guide_overlap_seconds < 0:
            raise ValueError("guide_overlap_seconds cannot be negative")
        if self.generation.max_clip_seconds < self.generation.min_clip_seconds:
            raise ValueError("clip seconds range is invalid")
        if (
            self.filter.min_clip_seconds <= 0
            or self.filter.max_clip_seconds < self.filter.min_clip_seconds
        ):
            raise ValueError("filter clip seconds range is invalid")
        if self.filter.quality_backend not in {"dnsmos", "utmos"}:
            raise ValueError("filter.quality_backend must be dnsmos or utmos")
        if self.filter.min_human_score < 0 or self.filter.min_human_score > 5:
            raise ValueError("min_human_score must be 0-5")
        weights = (
            self.benchmark.similarity_weight
            + self.benchmark.naturalness_weight
            + self.benchmark.pitch_weight
            + self.benchmark.artifact_weight
        )
        if abs(weights - 1.0) > 1e-6:
            raise ValueError("benchmark weights must sum to 1")
        if self.workflow.guide_source != "user_singing":
            raise ValueError("workflow.guide_source must be user_singing")
        if self.workflow.target_anchor not in {"designed", "existing"}:
            raise ValueError("workflow.target_anchor must be designed or existing")
        if self.workflow.reference_policy != "original_anchor_only":
            raise ValueError(
                "workflow.reference_policy must be original_anchor_only"
            )
        if self.export.sample_rate <= 0 or self.export.channels != 1:
            raise ValueError("export must use mono audio with a positive sample rate")
        if (
            self.preprocess.min_clip_seconds <= 0
            or self.preprocess.max_clip_seconds
            < self.preprocess.min_clip_seconds
        ):
            raise ValueError("preprocess clip seconds range is invalid")

