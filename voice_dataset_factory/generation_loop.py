from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .adapters.base import VoiceConversionAdapter
from .config import GenerationConfig
from .state import RunState
from .stages.generate import generate_candidates


@dataclass(frozen=True)
class GenerationLoopResult:
    outputs: list[Path]
    minutes_generated: float
    budget_exhausted: bool


def generation_loop(
    guide_paths: list[str | Path],
    anchor_path: str | Path,
    adapter: VoiceConversionAdapter,
    config: GenerationConfig,
    output_dir: str | Path,
    state: RunState,
    duration_reader: Callable[[Path], float],
) -> GenerationLoopResult:
    output_dir = Path(output_dir)
    outputs: list[Path] = []
    generated_minutes = 0.0
    budget_minutes = config.generation_budget_minutes
    for _pass in range(config.generation_passes):
        for guide in guide_paths:
            guide_path = Path(guide)
            batch = generate_candidates(
                [guide_path],
                anchor_path,
                adapter,
                config,
                output_dir / f"pass-{_pass + 1}",
                state,
            )
            for path in batch:
                outputs.append(path)
                generated_minutes += duration_reader(path) / 60
                if generated_minutes >= budget_minutes:
                    return GenerationLoopResult(
                        outputs=outputs,
                        minutes_generated=generated_minutes,
                        budget_exhausted=True,
                    )
    return GenerationLoopResult(
        outputs=outputs,
        minutes_generated=generated_minutes,
        budget_exhausted=generated_minutes >= budget_minutes,
    )
