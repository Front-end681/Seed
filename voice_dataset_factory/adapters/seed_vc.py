from __future__ import annotations

import subprocess
from pathlib import Path


class SeedVCAdapter:
    def __init__(
        self,
        repo_dir: str | Path,
        checkpoint: str | Path | None = None,
        config: str | Path | None = None,
        diffusion_steps: int = 40,
        inference_cfg_rate: float = 0.7,
        python: str = "python",
    ):
        self.repo_dir = Path(repo_dir)
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.config = str(config) if config else None
        self.diffusion_steps = diffusion_steps
        self.inference_cfg_rate = inference_cfg_rate
        self.python = python

    def convert(
        self,
        guide_path: str | Path,
        anchor_path: str | Path,
        semitone_shift: int,
        output_path: str | Path,
    ) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output_dir = output.parent / (output.stem + "_seed_vc")
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            self.python,
            str(self.repo_dir / "inference.py"),
            "--source",
            str(guide_path),
            "--target",
            str(anchor_path),
            "--output",
            str(output_dir),
            "--diffusion-steps",
            str(self.diffusion_steps),
            "--length-adjust",
            "1.0",
            "--inference-cfg-rate",
            str(self.inference_cfg_rate),
            "--f0-condition",
            "True",
            "--auto-f0-adjust",
            "False",
            "--semi-tone-shift",
            str(semitone_shift),
            "--fp16",
            "True",
        ]
        if self.checkpoint is not None:
            command.extend(["--checkpoint", self.checkpoint])
        if self.config is not None:
            command.extend(["--config", self.config])
        subprocess.run(command, cwd=self.repo_dir, check=True)
        candidates = sorted(output_dir.glob("*.wav"))
        if not candidates:
            raise RuntimeError(f"Seed-VC produced no WAV: {output_dir}")
        candidates[0].replace(output)
        return output

