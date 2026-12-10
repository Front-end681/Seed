from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import numpy as np


class VoxCPM2Adapter:
    def __init__(
        self,
        revision: str = "main",
        device: str = "cuda",
        model_dir: str | Path | None = None,
    ):
        self.revision = revision
        self.device = device
        self.model_dir = Path(model_dir) if model_dir else None

    def design(self, prompt: str, seed: int, output_path: str | Path) -> Path:
        try:
            import soundfile as sf
            import torch
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError("voxcpm is unavailable; install it in Colab") from exc
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model_source = str(self.model_dir) if self.model_dir else "openbmb/VoxCPM2"
        if self.model_dir is None and self.revision != "unpinned":
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise RuntimeError(
                    "huggingface_hub is unavailable; install it in Colab"
                ) from exc
            model_source = snapshot_download(
                repo_id=model_source,
                revision=self.revision,
            )
        model: Any = VoxCPM.from_pretrained(
            model_source,
            load_denoiser=False,
            optimize=False,
            device=self.device,
        )
        wav = model.generate(
            text=f"({prompt})",
            cfg_value=2.0,
            inference_timesteps=10,
            seed=seed,
        )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output, wav, model.tts_model.sample_rate)
        return output

