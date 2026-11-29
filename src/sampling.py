"""Trajectory query index selection."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def fixed_progress_indices(
    n_states: int,
    progresses: Sequence[float],
) -> tuple[int, ...]:
    """Map fixed denoising progresses to the same indices used by E3-B."""

    if n_states <= 0:
        raise ValueError("n_states must be positive")
    if not progresses:
        raise ValueError("progresses must not be empty")
    values = tuple(float(value) for value in progresses)
    if any(not math.isfinite(value) or not 0.0 < value < 1.0 for value in values):
        raise ValueError("fixed progresses must be finite and in (0, 1)")
    indices = tuple(min(n_states - 1, math.ceil(value * n_states) - 1) for value in values)
    if tuple(sorted(indices)) != indices or len(set(indices)) != len(indices):
        raise ValueError("fixed progresses must map to distinct increasing trajectory indices")
    return indices


def sample_query_indices(
    n_states: int,
    k: int,
    bias: str,
    *,
    rng: random.Random | None = None,
) -> tuple[int, ...]:
    if n_states <= 0:
        raise ValueError("n_states must be positive")
    query_count = max(1, min(int(k), n_states))
    if query_count == n_states:
        return tuple(range(n_states))

    generator = rng or random
    normalized = str(bias or "low_t").lower()
    if normalized == "uniform":
        return tuple(sorted(generator.sample(range(n_states), query_count)))
    if normalized == "stratified":
        width = n_states / query_count
        return tuple(
            sorted(
                min(int((index + generator.random()) * width), n_states - 1)
                for index in range(query_count)
            )
        )

    parameters = {
        "high_t": (2.0, 5.0),
        "mid_t": (5.0, 5.0),
        "low_t": (5.0, 2.0),
    }
    if normalized not in parameters:
        raise ValueError(f"Unknown query bias: {bias!r}")
    alpha, beta = parameters[normalized]
    chosen: set[int] = set()
    attempts = 0
    while len(chosen) < query_count and attempts < 50 * query_count:
        position = generator.betavariate(alpha, beta)
        chosen.add(min(max(int(position * n_states), 0), n_states - 1))
        attempts += 1
    while len(chosen) < query_count:
        chosen.add(generator.randrange(n_states))
    return tuple(sorted(chosen))
