from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

import numpy as np

from .adapters.base import SpeakerEmbeddingAdapter
from .adapters.speaker import cosine_similarity
from .io import read_mono
from .metrics import pitch_median_and_cv
from .stages.anchor import AnchorMetrics


@dataclass(frozen=True)
class VadSegment:
    path: Path
    start: int
    end: int


def vad_segments(
    audio: np.ndarray,
    sample_rate: int,
    top_db: float = 35,
    min_duration: float = 0.5,
) -> list[tuple[int, int]]:
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("librosa is unavailable; install it in Colab") from exc
    intervals = librosa.effects.split(
        audio,
        top_db=top_db,
        frame_length=max(1024, int(sample_rate * 0.02)),
        hop_length=max(256, int(sample_rate * 0.01)),
    )
    minimum_samples = int(min_duration * sample_rate)
    return [
        (int(start), int(end))
        for start, end in intervals
        if int(end) - int(start) >= minimum_samples
    ]


def write_vad_segments(
    input_path: str | Path,
    output_dir: str | Path,
    top_db: float = 35,
    min_duration: float = 0.5,
) -> list[VadSegment]:
    import soundfile as sf

    audio, sample_rate = read_mono(input_path)
    intervals = vad_segments(audio, sample_rate, top_db, min_duration)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[VadSegment] = []
    for index, (start, end) in enumerate(intervals):
        output = output_dir / f"segment_{index:03d}.wav"
        sf.write(output, audio[start:end], sample_rate)
        outputs.append(VadSegment(output, start, end))
    return outputs


def snr_db(audio: np.ndarray, sample_rate: int) -> float:
    frame_length = max(int(sample_rate * 0.02), 1)
    frames = [
        audio[index : index + frame_length]
        for index in range(0, len(audio), frame_length)
    ]
    rms = np.asarray([np.sqrt(np.mean(frame * frame)) for frame in frames])
    peak = float(np.max(rms))
    active = rms[rms >= peak * 0.1]
    noise = rms[rms < peak * 0.1]
    if len(active) == 0 or len(noise) == 0:
        return 0.0
    active_rms = float(np.median(active))
    noise_rms = float(np.median(noise)) if len(noise) else 1e-9
    if noise_rms <= 1e-9:
        return 100.0
    return float(20 * np.log10(max(active_rms / noise_rms, 1e-9)))


def bleed_score(
    vocal_audio: np.ndarray,
    instrumental_audio: np.ndarray,
    sample_rate: int,
) -> float:
    if len(vocal_audio) != len(instrumental_audio):
        length = min(len(vocal_audio), len(instrumental_audio))
        vocal_audio = vocal_audio[:length]
        instrumental_audio = instrumental_audio[:length]
    frame_length = max(int(sample_rate * 0.02), 1)
    vocal_rms = np.asarray(
        [
            np.sqrt(np.mean(vocal_audio[index : index + frame_length] ** 2))
            for index in range(0, len(vocal_audio), frame_length)
        ]
    )
    instrumental_rms = np.asarray(
        [
            np.sqrt(
                np.mean(instrumental_audio[index : index + frame_length] ** 2)
            )
            for index in range(0, len(instrumental_audio), frame_length)
        ]
    )
    length = min(len(vocal_rms), len(instrumental_rms))
    if length < 2:
        return 1.0
    vocal_values = vocal_rms[:length]
    instrumental_values = instrumental_rms[:length]
    if np.std(vocal_values) <= 1e-12 or np.std(instrumental_values) <= 1e-12:
        return 1.0
    correlation = np.corrcoef(vocal_values, instrumental_values)[0, 1]
    if not np.isfinite(correlation):
        return 1.0
    return float(np.clip(abs(correlation), 0.0, 1.0))


def compute_anchor_metrics(
    segment_paths: list[str | Path],
    instrumental_path: str | Path,
    speaker_adapter: SpeakerEmbeddingAdapter,
    segment_offsets: list[tuple[int, int]],
) -> list[AnchorMetrics]:
    segment_paths = [Path(path) for path in segment_paths]
    instrumental, instrumental_rate = read_mono(instrumental_path)
    embeddings: list[list[float]] = []
    raw: list[tuple[Path, np.ndarray, int]] = []
    for path in segment_paths:
        audio, sample_rate = read_mono(path)
        raw.append((path, audio, sample_rate))
        embeddings.append(speaker_adapter.embedding(path))
    mean_embedding = np.mean(np.asarray(embeddings), axis=0).tolist()
    metrics: list[AnchorMetrics] = []
    for (path, audio, sample_rate), (start, end) in zip(
        raw, segment_offsets
    ):
        if sample_rate != instrumental_rate:
            import librosa

            instrumental_resampled = librosa.resample(
                instrumental,
                orig_sr=instrumental_rate,
                target_sr=sample_rate,
            )
        else:
            instrumental_resampled = instrumental
        median_f0, pitch_cv = pitch_median_and_cv(audio, sample_rate)
        if median_f0 <= 0:
            pitch_cv = 1.0
        embedding = embeddings[len(metrics)]
        consistency = cosine_similarity(embedding, mean_embedding)
        metrics.append(
            AnchorMetrics(
                path=path,
                duration_seconds=len(audio) / sample_rate,
                snr_db=snr_db(audio, sample_rate),
                speaker_consistency=consistency,
                pitch_cv=pitch_cv,
                bleed=bleed_score(
                    audio,
                    instrumental_resampled[
                        int(start * sample_rate / instrumental_rate):
                        int(end * sample_rate / instrumental_rate)
                    ],
                    sample_rate,
                ),
            )
        )
    return metrics
