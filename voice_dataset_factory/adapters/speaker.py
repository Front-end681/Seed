from __future__ import annotations

from pathlib import Path

import numpy as np


class ECAPAAdapter:
    def __init__(
        self,
        savedir: str | Path,
        source: str = "speechbrain/spkrec-ecapa-voxceleb",
        device: str = "cuda",
    ):
        self.source = source
        self.savedir = Path(savedir)
        self.device = device

    def embedding(self, audio_path: str | Path) -> list[float]:
        try:
            import torch
            import torchaudio
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise RuntimeError("speechbrain/torchaudio is unavailable") from exc
        classifier = EncoderClassifier.from_hparams(
            source=self.source,
            savedir=str(self.savedir),
            run_opts={"device": self.device},
        )
        signal, sample_rate = torchaudio.load(str(audio_path))
        if sample_rate != 16000:
            signal = torchaudio.functional.resample(signal, sample_rate, 16000)
        with torch.no_grad():
            vector = classifier.encode_batch(signal.to(self.device))
        return vector.squeeze().cpu().tolist()


class WavLMAdapter:
    def __init__(
        self,
        cache_dir: str | Path,
        model_id: str = "microsoft/wavlm-base-plus-sv",
        device: str = "cuda",
    ):
        self.model_id = model_id
        self.cache_dir = Path(cache_dir)
        self.device = device

    def embedding(self, audio_path: str | Path) -> list[float]:
        try:
            import soundfile as sf
            import torch
            from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        except ImportError as exc:
            raise RuntimeError("transformers is unavailable") from exc
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            self.model_id, cache_dir=str(self.cache_dir)
        )
        model = WavLMForXVector.from_pretrained(
            self.model_id, cache_dir=str(self.cache_dir)
        ).to(self.device)
        audio, sample_rate = sf.read(audio_path)
        if sample_rate != 16000:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        inputs = feature_extractor([audio], padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            vector = model(**inputs).embeddings
        return torch.nn.functional.normalize(vector, dim=-1).squeeze().cpu().tolist()


def cosine_similarity(left: list[float], right: list[float]) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)
