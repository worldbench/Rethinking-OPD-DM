"""Distillation method contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from src.backends.base import OPDBackend
from src.data import PromptRecord
from src.routing import Route
from src.state import TrajectoryState


@dataclass(frozen=True)
class MethodContext:
    backend: OPDBackend
    sample: PromptRecord
    route: Route
    trajectory: tuple[TrajectoryState, ...]
    options: Mapping[str, Any]
    loss_options: Mapping[str, Any] | None = None
    step: int = 1
    max_steps: int = 1


@dataclass(frozen=True)
class MethodResult:
    loss: torch.Tensor
    metrics: Mapping[str, float]
    queried_indices: tuple[int, ...]
    gradient_target: str | None = None


class DistillationMethod(ABC):
    @abstractmethod
    def compute(self, context: MethodContext) -> MethodResult:
        raise NotImplementedError

    def term_count(self, context: MethodContext) -> int:
        """Number of independently backpropagated loss terms for one trajectory."""

        del context
        return 1

    def loss_reduction(self, context: MethodContext) -> str:
        """Reduction used across dense trajectory terms.

        Methods choose this explicitly when a trajectory has multiple terms.
        The engine always averages across samples; ``sum`` additionally keeps
        all dense trajectory terms in the objective, while ``mean`` averages
        those terms before the optimizer update.
        """

        del context
        return "mean"

    def compute_terms(self, context: MethodContext) -> Iterator[MethodResult]:
        """Yield losses one at a time so dense methods do not retain every graph."""

        yield self.compute(context)


def dense_prefix_indices(length: int, fraction: float) -> tuple[int, ...]:
    if length <= 0:
        raise ValueError("A trajectory must contain at least one state")
    if not 0 < fraction <= 1:
        raise ValueError("timestep_fraction must be in (0, 1]")
    count = max(1, min(length, int(length * fraction)))
    return tuple(range(count))


def representation_loss_for_pair(
    context: MethodContext,
    student,
    teacher,
) -> torch.Tensor | None:
    """Compute the shared representation auxiliary loss for one field query."""

    from src.losses import representation_mse

    config = _representation_config(context)
    if not bool(config.get("enabled", False)):
        return None
    return representation_mse(
        student.representations,
        teacher.representations,
        normalize=bool(config.get("normalize", False)),
    )


def add_representation_objective(
    primary_loss: torch.Tensor,
    representation_losses: list[torch.Tensor],
    context: MethodContext,
    *,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Attach the optional early representation-alignment objective."""

    config = _representation_config(context)
    if not bool(config.get("enabled", False)):
        return primary_loss, {}
    if not representation_losses:
        raise ValueError("Representation loss is enabled but no feature pairs were collected")

    if reduction not in {"mean", "sum"}:
        raise ValueError("Representation objective reduction must be mean or sum")
    representation_values = torch.stack(representation_losses)
    representation_loss = getattr(representation_values, reduction)()
    representation_metric = representation_values.mean()
    weight = _effective_representation_weight(config, context.step, context.max_steps)
    total = primary_loss + weight * representation_loss
    return total, {
        "representation_mse": float(representation_metric.detach()),
        "representation_weight": weight,
    }


def _representation_config(context: MethodContext) -> Mapping[str, Any]:
    losses = context.loss_options or {}
    config = losses.get("representation", {})
    return config if isinstance(config, Mapping) else {}


def _effective_representation_weight(config: Mapping[str, Any], step: int, max_steps: int) -> float:
    weight = float(config.get("weight", 0.0))
    schedule = str(config.get("schedule", "constant")).lower()
    if schedule == "constant":
        return weight
    if schedule != "early_decay":
        raise ValueError("representation.schedule must be constant or early_decay")
    warmup_steps = max(1, int(max_steps * float(config.get("warmup_fraction", 0.2))))
    progress = min(1.0, max(0.0, (step - 1) / warmup_steps))
    return weight * (1.0 - progress)
