from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from .anchor_metrics import snr_db
from .config import PreprocessConfig
from .io import atomic_write_audio, read_mono


def _simple_vad(
    audio: np.ndarray,
    sample_rate: int,
    top_db: float,
) -> list[tuple[int, int]]:
    frame_length = max(int(sample_rate * 0.02), 1)
    threshold = 10 ** (-top_db / 20)
    active = []
    for index in range(0, len(audio), frame_length):
        frame = audio[index : index + frame_length]
        rms = float(np.sqrt(np.mean(frame * frame)))
        active.append(rms > threshold)
    intervals: list[tuple[int, int]] = []
    start = None
    for index, is_active in enumerate(active):
        if is_active and start is None:
            start = index * frame_length
        if start is not None and (not is_active or index == len(active) - 1):
            end = min((index + 1) * frame_length, len(audio))
            intervals.append((start, end))
            start = None
    return intervals


@dataclass(frozen=True)
class GuideClip:
    path: Path
    source: Path
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    snr_db: float
    silence_ratio: float


def prepare_guide_clips(
    source_path: str | Path,
    output_dir: str | Path,
    config: PreprocessConfig,
) -> list[GuideClip]:
    source = Path(source_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio, sample_rate = read_mono(source)
    intervals = _simple_vad(audio, sample_rate, config.top_db)
    clips: list[GuideClip] = []
    clip_index = 0
    overlap = int(config.overlap_seconds * sample_rate)
    target = int(config.target_clip_seconds * sample_rate)
    minimum = int(config.min_clip_seconds * sample_rate)
    maximum = int(config.max_clip_seconds * sample_rate)
    for start, end in intervals:
        cursor = start
        while cursor < end:
            stop = min(cursor + target, end)
            if stop - cursor < minimum:
                if cursor + minimum <= end:
                    stop = cursor + minimum
                else:
                    break
            stop = min(stop, cursor + maximum)
            segment = audio[cursor:stop]
            frame_length = max(int(sample_rate * 0.02), 1)
            rms = np.asarray(
                [
                    np.sqrt(np.mean(segment[i : i + frame_length] ** 2))
                    for i in range(0, len(segment), frame_length)
                ]
            )
            silence_ratio = float(np.mean(rms < 0.01))
            measured_snr = snr_db(audio, sample_rate)
            if (
                measured_snr >= config.min_snr_db
                and silence_ratio <= config.max_silence_ratio
            ):
                output = output_dir / f"{source.stem}_{clip_index:04d}.wav"
                atomic_write_audio(output, segment, sample_rate)
                clips.append(
                    GuideClip(
                        path=output,
                        source=source,
                        start_seconds=cursor / sample_rate,
                        end_seconds=stop / sample_rate,
                        duration_seconds=len(segment) / sample_rate,
                        snr_db=measured_snr,
                        silence_ratio=silence_ratio,
                    )
                )
                clip_index += 1
            cursor = max(stop - overlap, cursor + 1)
    return clips

