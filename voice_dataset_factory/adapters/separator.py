from __future__ import annotations

from pathlib import Path
from typing import Any


class AudioSeparatorAdapter:
    def __init__(
        self,
        model_filename: str,
        model_file_dir: str | Path,
        output_dir: str | Path,
        sample_rate: int = 44100,
    ):
        self.model_filename = model_filename
        self.model_file_dir = Path(model_file_dir)
        self.output_dir = Path(output_dir)
        self.sample_rate = sample_rate

    def separate(self, input_path: str | Path) -> list[Path]:
        try:
            from audio_separator.separator import Separator
        except ImportError as exc:
            raise RuntimeError(
                "python-audio-separator is unavailable; install it in Colab"
            ) from exc

        self.output_dir.mkdir(parents=True, exist_ok=True)
        separator: Any = Separator(
            output_dir=str(self.output_dir),
            output_format="WAV",
            sample_rate=self.sample_rate,
            model_file_dir=str(self.model_file_dir),
        )
        separator.load_model(model_filename=self.model_filename)
        outputs = separator.separate(str(input_path))
        return [Path(path) for path in outputs]

