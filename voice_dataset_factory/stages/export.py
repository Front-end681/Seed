from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.signal

from ..config import ExportConfig
from ..io import atomic_write_audio, read_mono
from .filter import CandidateMetrics, register_minutes


def export_dataset(
    candidates: list[CandidateMetrics],
    output_dir: str | Path,
    config: ExportConfig,
    rejected: list[tuple[CandidateMetrics, str]] | None = None,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    dataset_dir = output_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    report_path = output_dir / "report.md"
    rows: list[dict[str, object]] = []

    for index, candidate in enumerate(candidates):
        audio, sample_rate = read_mono(candidate.path)
        if sample_rate != config.sample_rate:
            audio = scipy.signal.resample(
                audio,
                round(len(audio) * config.sample_rate / sample_rate),
            )
        output = dataset_dir / f"{index:05d}.wav"
        atomic_write_audio(output, np.asarray(audio, dtype=np.float32), config.sample_rate)
        rows.append(
            {
                "file": str(output),
                "source": str(candidate.path),
                "duration_seconds": candidate.duration_seconds,
                "similarity": candidate.similarity,
                "pitch_drift_semitones": candidate.pitch_drift_semitones,
                "mos": candidate.mos,
                "register": candidate.register,
                "vowel_consonant_score": candidate.vowel_consonant_score,
            }
        )

    fields = list(rows[0].keys()) if rows else [
        "file",
        "source",
        "duration_seconds",
        "similarity",
        "pitch_drift_semitones",
        "mos",
        "register",
        "vowel_consonant_score",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    minutes = register_minutes(candidates)
    kept = sum(candidate.duration_seconds for candidate in candidates) / 60
    report = [
        "# Voice Dataset Factory report",
        "",
        f"- Kept: {kept:.2f} minutes",
        f"- Files: {len(candidates)}",
        "",
        "## Minutes per register",
        "",
    ]
    report.extend(f"- {name}: {value:.2f}" for name, value in sorted(minutes.items()))
    similarities = [candidate.similarity for candidate in candidates]
    pitch_drifts = [
        abs(candidate.pitch_drift_semitones) for candidate in candidates
    ]
    mos_scores = [candidate.mos for candidate in candidates]
    human_scores = [
        candidate.human_score
        for candidate in candidates
        if candidate.human_score > 0
    ]
    report.extend(["", "## Objective statistics", ""])
    if similarities:
        report.extend(
            [
                f"- Similarity mean/min/p95: "
                f"{np.mean(similarities):.3f}/"
                f"{np.min(similarities):.3f}/"
                f"{np.percentile(similarities, 95):.3f}",
                f"- Pitch drift mean/p95: "
                f"{np.mean(pitch_drifts):.3f}/"
                f"{np.percentile(pitch_drifts, 95):.3f}",
                f"- MOS mean/min/p95: "
                f"{np.mean(mos_scores):.3f}/"
                f"{np.min(mos_scores):.3f}/"
                f"{np.percentile(mos_scores, 95):.3f}",
            ]
        )
    if human_scores:
        report.append(
            f"- Human score mean/min/p95: "
            f"{np.mean(human_scores):.2f}/"
            f"{np.min(human_scores):.2f}/"
            f"{np.percentile(human_scores, 95):.2f}"
        )
    rejection_counts = Counter(reason for _, reason in (rejected or []))
    report.extend(["", "## Rejection reasons", ""])
    if rejection_counts:
        report.extend(
            f"- {reason}: {count}"
            for reason, count in sorted(rejection_counts.items())
        )
    else:
        report.append("- None")
    report.extend(
        [
            "",
            "## Known limitations",
            "",
            "- Similarity is measured, not guaranteed.",
            "- MOS is a model prediction, not a human listening test.",
            "- The dataset is ready for manual RVC training in Applio.",
        ]
    )
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest_path, report_path
