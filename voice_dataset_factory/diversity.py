from __future__ import annotations

from .config import FilterConfig
from .stages.filter import CandidateMetrics


def balance_candidates(
    candidates: list[CandidateMetrics],
    config: FilterConfig,
) -> list[CandidateMetrics]:
    if not candidates:
        return []
    by_register: dict[str, list[CandidateMetrics]] = {}
    for candidate in candidates:
        by_register.setdefault(candidate.register, []).append(candidate)
    selected: list[CandidateMetrics] = []
    target_seconds = config.diversity_target_minutes_per_register * 60
    while True:
        incomplete = [
            register
            for register, items in by_register.items()
            if sum(item.duration_seconds for item in items) > 0
            and sum(
                item.duration_seconds
                for item in selected
                if item.register == register
            )
            < target_seconds
        ]
        if not incomplete:
            break
        register = min(
            incomplete,
            key=lambda name: sum(
                item.duration_seconds
                for item in selected
                if item.register == name
            ),
        )
        available = [
            item
            for item in by_register[register]
            if item not in selected
        ]
        if not available:
            break
        candidate = max(
            available,
            key=lambda item: (
                item.vowel_consonant_score,
                item.similarity,
                item.human_score,
            ),
        )
        selected.append(candidate)
    return selected
