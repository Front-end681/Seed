from __future__ import annotations

from pathlib import Path

from ..adapters.base import VoiceConversionAdapter
from ..config import GenerationConfig
from ..state import RunState, file_hash


def generate_candidates(
    guide_paths: list[str | Path],
    anchor_path: str | Path,
    adapter: VoiceConversionAdapter,
    config: GenerationConfig,
    output_dir: str | Path,
    state: RunState,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    anchor_hash = file_hash(anchor_path)
    for guide in guide_paths:
        guide_path = Path(guide)
        for shift in config.semitone_shifts:
            output = output_dir / (
                f"{guide_path.stem}_shift{shift:+d}.wav"
            )
            if state.is_complete(
                output,
                guide_path,
                {"anchor_hash": anchor_hash, "reference_policy": "original_anchor_only"},
            ):
                generated.append(output)
                continue
            adapter.convert(guide_path, anchor_path, shift, output)
            if not output.exists():
                raise RuntimeError(f"conversion adapter did not create {output}")
            state.record(
                output,
                guide_path,
                {
                    "anchor": str(anchor_path),
                    "anchor_hash": anchor_hash,
                    "reference_policy": "original_anchor_only",
                    "semitone_shift": shift,
                    "model": "seed_vc",
                },
            )
            generated.append(output)
    return generated

