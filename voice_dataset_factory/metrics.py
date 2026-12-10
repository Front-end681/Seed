from __future__ import annotations

from pathlib import Path

import numpy as np

from .adapters.base import QualityMetricAdapter, SpeakerEmbeddingAdapter
from .adapters.speaker import cosine_similarity
from .io import read_mono
from .stages.filter import CandidateMetrics


def pitch_median_and_cv(audio: np.ndarray, sample_rate: int) -> tuple[float, float]:
    try:
        import parselmouth
    except ImportError as exc:
        raise RuntimeError("parselmouth is unavailable; install it in Colab") from exc
    sound = parselmouth.Sound(audio, sampling_frequency=sample_rate)
    pitch = sound.to_pitch_ac(
        time_step=0.01,
        pitch_floor=50,
        pitch_ceiling=1200,
    )
    frequencies = pitch.selected_array["frequency"]
    voiced = frequencies[frequencies > 0]
    if len(voiced) == 0:
        return 0.0, 1.0
    median = float(np.median(voiced))
    cv = float(np.std(voiced) / max(median, 1.0))
    return median, cv


def pitch_drift_semitones(
    guide_path: str | Path,
    candidate_path: str | Path,
) -> float:
    guide, guide_rate = read_mono(guide_path)
    candidate, candidate_rate = read_mono(candidate_path)
    guide_f0, _ = pitch_median_and_cv(guide, guide_rate)
    candidate_f0, _ = pitch_median_and_cv(candidate, candidate_rate)
    if guide_f0 <= 0 or candidate_f0 <= 0:
        return 999.0
    return float(12 * np.log2(candidate_f0 / guide_f0))


def pitch_contour_metrics(
    guide_path: str | Path,
    candidate_path: str | Path,
) -> tuple[float, float, float]:
    try:
        import parselmouth
    except ImportError as exc:
        raise RuntimeError("parselmouth is unavailable") from exc
    values: list[np.ndarray] = []
    for path in (guide_path, candidate_path):
        audio, sample_rate = read_mono(path)
        sound = parselmouth.Sound(audio, sampling_frequency=sample_rate)
        pitch = sound.to_pitch_ac(
            time_step=0.01,
            pitch_floor=50,
            pitch_ceiling=1200,
        )
        frequencies = pitch.selected_array["frequency"]
        values.append(frequencies[frequencies > 0])
    length = min(len(values[0]), len(values[1]))
    if length < 2:
        return 999.0, 1.0, 1.0
    guide = values[0][:length]
    candidate = values[1][:length]
    semitone_drift = np.abs(12 * np.log2(candidate / guide))
    p95 = float(np.percentile(semitone_drift, 95))
    jumps = np.abs(np.diff(candidate)) / np.maximum(candidate[:-1], 1)
    jump_ratio = float(np.mean(jumps > 0.15))
    octave_error_ratio = float(
        np.mean(np.abs(np.log2(candidate / guide) - np.round(np.log2(candidate / guide))) > 0.15)
    )
    return p95, jump_ratio, octave_error_ratio


def audio_fingerprint(audio: np.ndarray, sample_rate: int) -> str:
    import hashlib

    if len(audio) == 0:
        return ""
    target = 16000
    if sample_rate != target:
        import librosa

        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target)
    frame = max(int(target * 0.02), 1)
    values = [
        float(np.sqrt(np.mean(audio[index : index + frame] ** 2)))
        for index in range(0, len(audio), frame)
    ]
    quantized = np.asarray(values, dtype=np.float32)
    quantized = (quantized * 100).astype(np.int16)
    return hashlib.sha256(quantized.tobytes()).hexdigest()


def artifact_and_phonetic_scores(
    audio: np.ndarray,
    sample_rate: int,
) -> tuple[float, float]:
    if len(audio) == 0:
        return 1.0, 0.0
    spectrum = np.abs(np.fft.rfft(audio))
    power = spectrum * spectrum
    power += 1e-12
    flatness = float(
        np.exp(np.mean(np.log(power))) / max(np.mean(power), 1e-12)
    )
    frequencies = np.fft.rfftfreq(len(audio), d=1 / sample_rate)
    high = float(np.sum(power[frequencies >= 5000]))
    total = float(np.sum(power))
    high_ratio = high / max(total, 1e-12)
    artifact = float(np.clip(0.6 * flatness + 0.4 * high_ratio, 0, 1))
    vowel_band = float(
        np.sum(power[(frequencies >= 300) & (frequencies <= 3000)])
    )
    consonant_band = float(
        np.sum(power[(frequencies > 3000) & (frequencies <= 8000)])
    )
    phonetic = float(
        np.clip(
            0.5 + 0.5 * (vowel_band - consonant_band)
            / max(vowel_band + consonant_band, 1e-12),
            0,
            1,
        )
    )
    return artifact, phonetic


def audio_rejection_stats(
    audio: np.ndarray, sample_rate: int
) -> tuple[float, float, float]:
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.999))
    frame_length = max(int(sample_rate * 0.02), 1)
    frames = [
        audio[index : index + frame_length]
        for index in range(0, len(audio), frame_length)
    ]
    rms = np.asarray([np.sqrt(np.mean(frame * frame)) for frame in frames])
    silence_ratio = float(np.mean(rms < 0.01))
    breath_only_ratio = float(np.mean((rms >= 0.01) & (rms < 0.025)))
    return clipping_ratio, silence_ratio, breath_only_ratio


def compute_candidate_metrics(
    candidate_path: str | Path,
    guide_path: str | Path,
    anchor_embedding: list[float],
    speaker_adapter: SpeakerEmbeddingAdapter,
    quality_adapter: QualityMetricAdapter,
) -> CandidateMetrics:
    candidate_path = Path(candidate_path)
    audio, sample_rate = read_mono(candidate_path)
    duration = len(audio) / sample_rate
    embedding = speaker_adapter.embedding(candidate_path)
    similarity = cosine_similarity(embedding, anchor_embedding)
    drift = pitch_drift_semitones(guide_path, candidate_path)
    contour_p95, jump_ratio, octave_ratio = pitch_contour_metrics(
        guide_path, candidate_path
    )
    clipping, silence, breath = audio_rejection_stats(audio, sample_rate)
    artifact, phonetic = artifact_and_phonetic_scores(audio, sample_rate)
    median_f0, _ = pitch_median_and_cv(audio, sample_rate)
    register = "low" if median_f0 < 150 else "mid" if median_f0 < 250 else "high"
    return CandidateMetrics(
        path=candidate_path,
        duration_seconds=duration,
        similarity=similarity,
        pitch_drift_semitones=drift,
        mos=quality_adapter.score(candidate_path),
        clipping_ratio=clipping,
        silence_ratio=silence,
        breath_only_ratio=breath,
        embedding=embedding,
        register=register,
        vowel_consonant_score=phonetic,
        pitch_contour_p95_semitones=contour_p95,
        pitch_jump_ratio=jump_ratio,
        octave_error_ratio=octave_ratio,
        fingerprint=audio_fingerprint(audio, sample_rate),
        artifact_score=artifact,
    )
