"""Backend contract shared by all distillation methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

from src.data import PromptRecord
from src.state import FieldPrediction, TrajectoryState


class OPDBackend(ABC):
    @abstractmethod
    def prepare(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def rollout(self, sample: PromptRecord) -> tuple[TrajectoryState, ...]:
        raise NotImplementedError

    @property
    def rollout_steps(self) -> int:
        """Number of states in a full rollout."""

        raise NotImplementedError(f"{type(self).__name__} does not expose rollout_steps")

    def prefix_rollout(
        self, sample: PromptRecord, max_state_index: int
    ) -> tuple[TrajectoryState, ...]:
        """Roll out only states ``0..max_state_index`` of the full trajectory.

        Backends that support this must return states identical to the first
        ``max_state_index + 1`` states of :meth:`rollout` for the same sample.
        """

        del sample, max_state_index
        raise NotImplementedError(f"{type(self).__name__} does not support prefix rollouts")

    @abstractmethod
    def student_field(self, state: TrajectoryState, sample: PromptRecord) -> FieldPrediction:
        raise NotImplementedError

    @abstractmethod
    def teacher_field(
        self, teacher: str, state: TrajectoryState, sample: PromptRecord
    ) -> FieldPrediction:
        raise NotImplementedError

    def prediction_from_velocity(
        self,
        velocity: torch.Tensor,
        state: TrajectoryState,
        representations: Mapping[str, torch.Tensor] | None = None,
    ) -> FieldPrediction:
        """Map a velocity at ``state`` through this backend's transition (target transforms)."""

        del velocity, state, representations
        raise NotImplementedError(f"{type(self).__name__} does not support target transforms")

    @abstractmethod
    def backward(self, loss: torch.Tensor) -> None:
        raise NotImplementedError

    @abstractmethod
    def optimizer_step(self) -> None:
        raise NotImplementedError

    def optimizer_step_for_route(self, route: str) -> Mapping[str, float]:
        """Step an optimizer whose history belongs only to this route."""

        raise NotImplementedError(
            f"{type(self).__name__} does not support route-local optimizer state"
        )

    def project_route_gradient(self, route: str) -> Mapping[str, float]:
        del route
        return {}

    def isolate_edit_gradient(
        self, route: str, *, step: int, after_step: int
    ) -> Mapping[str, float]:
        del route, step, after_step
        raise NotImplementedError(f"{type(self).__name__} does not support edit isolation")

    def skip_shared_lora_on_private_edit_step(self, route: str) -> Mapping[str, float]:
        del route
        raise NotImplementedError(
            f"{type(self).__name__} does not support private-edit optimizer ownership"
        )

    @abstractmethod
    def save(
        self,
        step: int,
        *,
        final: bool = False,
        checkpoint_name: str | None = None,
        training_state: Mapping[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    def resume(self, checkpoint: str) -> Mapping[str, Any]:
        raise NotImplementedError(f"{type(self).__name__} does not implement strict resume")

    @property
    def process_index(self) -> int:
        return 0

    @property
    def num_processes(self) -> int:
        return 1

    @property
    def is_main_process(self) -> bool:
        return self.process_index == 0

    def gradient_sync_context(self, *, sync: bool) -> AbstractContextManager[Any]:
        del sync
        return nullcontext()

    def gradient_target_context(self, target: str | None) -> AbstractContextManager[Any]:
        if target in (None, "all"):
            return nullcontext()
        raise NotImplementedError(
            f"{type(self).__name__} does not support gradient target {target!r}"
        )

    def wait_for_everyone(self) -> None:
        return

    def synchronize_training(self) -> None:
        """Finish asynchronous training work at an update timing boundary."""

    def max_training_seconds(self, seconds: float) -> float:
        """Return the slowest rank's measured update duration."""

        return float(seconds)

    def training_hardware(self) -> Mapping[str, Any]:
        return {"gpu_count": self.num_processes, "gpu_model": None}

    def close(self) -> None:
        return None
