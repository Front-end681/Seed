from __future__ import annotations

from pathlib import Path
from typing import Protocol


class SeparatorAdapter(Protocol):
    def separate(self, input_path: str | Path) -> list[Path]: ...


class VoiceDesignAdapter(Protocol):
    def design(self, prompt: str, seed: int, output_path: str | Path) -> Path: ...


class VoiceConversionAdapter(Protocol):
    def convert(
        self,
        guide_path: str | Path,
        anchor_path: str | Path,
        semitone_shift: int,
        output_path: str | Path,
    ) -> Path: ...


class SpeakerEmbeddingAdapter(Protocol):
    def embedding(self, audio_path: str | Path) -> list[float]: ...


class QualityMetricAdapter(Protocol):
    def score(self, audio_path: str | Path) -> float: ...

