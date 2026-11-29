"""Backend-neutral trajectory and transition data structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class TrajectoryState:
    latents: torch.Tensor
    next_latents: torch.Tensor
    timestep: torch.Tensor
    step_index: int
    delta_t: float
    transition_variance: torch.Tensor | None = None
    extras: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class FieldPrediction:
    velocity: torch.Tensor
    transition_mean: torch.Tensor
    transition_variance: torch.Tensor | None
    representations: Mapping[str, torch.Tensor] | None = None
