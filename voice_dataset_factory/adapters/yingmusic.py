from __future__ import annotations

import subprocess
from pathlib import Path


class YingMusicAdapter:
    supports_semitone_shifts = False

    def __init__(
        self,
        repo_dir: str | Path,
        checkpoint: str | Path,
        config: str | Path,
        diffusion_steps: int = 100,
        cuda: int = 0,
        fp16: bool = True,
        python: str = "python",
    ):
        self.repo_dir = Path(repo_dir)
        self.checkpoint = Path(checkpoint)
        self.config = Path(config)
        self.diffusion_steps = diffusion_steps
        self.cuda = cuda
        self.fp16 = fp16
        self.python = python

    def convert(
        self,
        guide_path: str | Path,
        anchor_path: str | Path,
        semitone_shift: int,
        output_path: str | Path,
    ) -> Path:
        if semitone_shift != 0:
            raise RuntimeError(
                "YingMusic-SVC adapter supports automatic F0 adaptation only; "
                "explicit semitone shifts are not exposed by upstream CLI"
            )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        expname = f"vf_{output.stem}"
        command = [
            self.python,
            str(self.repo_dir / "my_inference.py"),
            "--source",
            str(guide_path),
            "--target",
            str(anchor_path),
            "--diffusion-steps",
            str(self.diffusion_steps),
            "--checkpoint",
            str(self.checkpoint),
            "--expname",
            expname,
            "--cuda",
            str(self.cuda),
            "--fp16",
            "True" if self.fp16 else "False",
            "--config",
            str(self.config),
        ]
        subprocess.run(command, cwd=self.repo_dir, check=True)
        generated_dir = self.repo_dir / "outputs" / expname
        candidates = sorted(generated_dir.glob("*.wav"))
        if not candidates:
            raise RuntimeError(f"YingMusic-SVC produced no WAV: {generated_dir}")
        candidates[0].replace(output)
        return output
