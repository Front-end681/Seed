from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np


class UTMOSAdapter:
    def __init__(self, repo_dir: str | Path, python: str = "python"):
        self.repo_dir = Path(repo_dir)
        self.python = python

    def score(self, audio_path: str | Path) -> float:
        output = Path(audio_path).with_suffix(".utmos.csv")
        command = [
            self.python,
            str(self.repo_dir / "predict.py"),
            "--mode",
            "predict_file",
            "--inp_path",
            str(audio_path),
            "--out_path",
            str(output),
        ]
        subprocess.run(command, cwd=self.repo_dir, check=True)
        with output.open("r", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise RuntimeError(f"UTMOS returned no score for {audio_path}")
        for key in ("mos", "score", "predicted_mos"):
            if key in rows[0]:
                return float(rows[0][key])
        raise RuntimeError(f"UTMOS CSV columns not recognized: {rows[0].keys()}")


class CallableQualityAdapter:
    def __init__(self, predictor: Callable[[Path], float]):
        self.predictor = predictor

    def score(self, audio_path: str | Path) -> float:
        return float(self.predictor(Path(audio_path)))


def dnsmos_polyfit(
    sig_raw: float,
    bak_raw: float,
    ovr_raw: float,
) -> tuple[float, float, float]:
    sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])(sig_raw)
    bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])(bak_raw)
    ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])(ovr_raw)
    return float(sig), float(bak), float(ovr)


class DNSMOSAdapter:
    def __init__(
        self,
        model_dir: str | Path,
        primary_filename: str = "sig_bak_ovr.onnx",
        p808_filename: str = "model_v8.onnx",
    ):
        self.model_dir = Path(model_dir)
        self.primary_path = self.model_dir / primary_filename
        self.p808_path = self.model_dir / p808_filename

    def score(self, audio_path: str | Path) -> float:
        try:
            import librosa
            import onnxruntime as ort
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "DNSMOS requires onnxruntime, librosa and soundfile"
            ) from exc
        if not self.primary_path.exists() or not self.p808_path.exists():
            raise FileNotFoundError(
                f"DNSMOS ONNX files missing under {self.model_dir}"
            )
        audio, input_sr = sf.read(audio_path, always_2d=True)
        audio = np.mean(audio, axis=1)
        if audio.size == 0:
            raise RuntimeError(f"DNSMOS received empty audio: {audio_path}")
        if input_sr != 16000:
            audio = librosa.resample(
                audio,
                orig_sr=input_sr,
                target_sr=16000,
            )
        target_length = int(9.01 * 16000)
        while len(audio) < target_length:
            audio = np.append(audio, audio)
        primary = ort.InferenceSession(
            str(self.primary_path),
            providers=["CPUExecutionProvider"],
        )
        p808 = ort.InferenceSession(
            str(self.p808_path),
            providers=["CPUExecutionProvider"],
        )
        num_hops = int(np.floor(len(audio) / 16000) - 9.01) + 1
        scores: list[float] = []
        for index in range(num_hops):
            segment = audio[
                int(index * 16000) : int((index + 9.01) * 16000)
            ]
            if len(segment) < target_length:
                continue
            primary_input = segment.astype(np.float32)[np.newaxis, :]
            mel = librosa.feature.melspectrogram(
                y=segment[:-160],
                sr=16000,
                n_fft=321,
                hop_length=160,
                n_mels=120,
            )
            mel = (librosa.power_to_db(mel, ref=np.max) + 40) / 40
            p808_input = mel.T.astype(np.float32)[np.newaxis, :, :]
            primary_raw = primary.run(
                None,
                {"input_1": primary_input},
            )[0][0]
            p808_raw = p808.run(
                None,
                {"input_1": p808_input},
            )[0][0][0]
            _, _, overall = dnsmos_polyfit(
                float(primary_raw[0]),
                float(primary_raw[1]),
                float(primary_raw[2]),
            )
            scores.append(overall)
        if not scores:
            raise RuntimeError(f"DNSMOS produced no score for {audio_path}")
        return float(np.mean(scores))
