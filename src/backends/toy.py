"""Tiny differentiable backend for method and orchestration smoke tests."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from src.backends.base import OPDBackend
from src.data import PromptRecord
from src.losses import gaussian_log_prob_mean
from src.state import FieldPrediction, TrajectoryState


class ToyBackend(OPDBackend):
    def __init__(self, options: Mapping[str, Any]):
        self._options = dict(options)
        self._latent_dim = int(self._options.get("latent_dim", 8))
        self._rollout_steps = int(self._options.get("rollout_steps", 8))
        self._noise_level = float(self._options.get("noise_level", 0.0))
        self._seed = int(self._options.get("seed", 2026))
        self._output_dir = (
            Path(str(self._options["output_dir"]))
            if self._options.get("output_dir") not in (None, "")
            else None
        )
        self._learning_rate = float(self._options.get("learning_rate", 1.0e-3))
        self._weight_decay = float(self._options.get("weight_decay", 0.0))
        self._gradient_clip = float(self._options.get("gradient_clip", 1.0))
        self._representation_layers = tuple(
            sorted({int(index) for index in self._options.get("representation_layers", ())})
        )
        if any(index != 0 for index in self._representation_layers):
            raise ValueError("Toy backend only exposes representation layer 0")
        self._student = torch.nn.Linear(self._latent_dim, self._latent_dim, bias=False)
        self._optimizer: torch.optim.Optimizer | None = None
        self._teacher_calls: list[tuple[str, int]] = []
        self._generator = torch.Generator().manual_seed(self._seed)

    @property
    def teacher_calls(self) -> tuple[tuple[str, int], ...]:
        return tuple(self._teacher_calls)

    def prepare(self) -> None:
        with torch.no_grad():
            self._student.weight.copy_(torch.eye(self._latent_dim) * 0.5)
        self._optimizer = torch.optim.AdamW(
            self._student.parameters(),
            lr=self._learning_rate,
            weight_decay=self._weight_decay,
        )
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def rollout_steps(self) -> int:
        return self._rollout_steps

    def prefix_rollout(
        self, sample: PromptRecord, max_state_index: int
    ) -> tuple[TrajectoryState, ...]:
        if not 0 <= int(max_state_index) < self._rollout_steps:
            raise ValueError("max_state_index must index a state of the full rollout")
        if self._noise_level > 0:
            raise ValueError("prefix rollouts are exact only for deterministic dynamics")
        return self.rollout(sample, _state_count=int(max_state_index) + 1)

    def rollout(
        self, sample: PromptRecord, _state_count: int | None = None
    ) -> tuple[TrajectoryState, ...]:
        state_count = self._rollout_steps if _state_count is None else int(_state_count)
        latents = self._prompt_vector(sample.prompt)
        states: list[TrajectoryState] = []
        delta_t = -1.0 / self._rollout_steps
        variance_value = self._noise_level**2 * abs(delta_t)
        variance = torch.tensor(variance_value) if variance_value > 0 else None
        with torch.no_grad():
            for index in range(state_count):
                timestep = torch.tensor(1.0 - index / self._rollout_steps)
                velocity = self._student(latents)
                mean = latents + delta_t * velocity
                if variance is None:
                    next_latents = mean
                else:
                    noise = torch.randn(
                        latents.shape,
                        generator=self._generator,
                        dtype=latents.dtype,
                        device=latents.device,
                    )
                    next_latents = mean + variance.sqrt() * noise
                states.append(
                    TrajectoryState(
                        latents=latents.detach().clone(),
                        next_latents=next_latents.detach().clone(),
                        timestep=timestep,
                        step_index=index,
                        delta_t=delta_t,
                        transition_variance=variance,
                        extras={
                            "old_transition_mean": mean.detach().clone(),
                            "old_log_prob": (
                                gaussian_log_prob_mean(next_latents, mean, variance).detach()
                                if variance is not None
                                else torch.zeros(latents.shape[0])
                            ),
                            "noise_scale_squared": (
                                variance / abs(delta_t) if variance is not None else None
                            ),
                        },
                    )
                )
                latents = next_latents
        return tuple(states)

    def student_field(self, state: TrajectoryState, sample: PromptRecord) -> FieldPrediction:
        del sample
        velocity = self._student(state.latents)
        return self._prediction(velocity, state, self._representations(velocity))

    def teacher_field(
        self, teacher: str, state: TrajectoryState, sample: PromptRecord
    ) -> FieldPrediction:
        del sample
        self._teacher_calls.append((teacher, state.step_index))
        scale = self._teacher_scale(teacher)
        velocity = state.latents.roll(shifts=1, dims=-1) * scale + 0.1
        return self._prediction(velocity.detach(), state, self._representations(velocity.detach()))

    def prediction_from_velocity(
        self,
        velocity: torch.Tensor,
        state: TrajectoryState,
        representations: Mapping[str, torch.Tensor] | None = None,
    ) -> FieldPrediction:
        return self._prediction(velocity, state, representations)

    def backward(self, loss: torch.Tensor) -> None:
        loss.backward()

    def optimizer_step(self) -> None:
        if self._optimizer is None:
            raise RuntimeError("ToyBackend.prepare() must be called before optimizer_step()")
        if self._gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(self._student.parameters(), self._gradient_clip)
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)

    def save(
        self,
        step: int,
        *,
        final: bool = False,
        checkpoint_name: str | None = None,
        training_state=None,
    ) -> None:
        del training_state
        if self._output_dir is None:
            return
        output = self._output_dir / (
            "final" if final else checkpoint_name or f"step-{step}"
        )
        output.mkdir(parents=True, exist_ok=True)
        state = {key: value.detach().cpu() for key, value in self._student.state_dict().items()}
        torch.save(state, output / "toy_student.pt")

    def _prediction(
        self,
        velocity: torch.Tensor,
        state: TrajectoryState,
        representations: Mapping[str, torch.Tensor] | None = None,
    ) -> FieldPrediction:
        mean = state.latents + state.delta_t * velocity
        return FieldPrediction(
            velocity=velocity,
            transition_mean=mean,
            transition_variance=state.transition_variance,
            representations=representations,
        )

    def _representations(self, velocity: torch.Tensor) -> dict[str, torch.Tensor] | None:
        if not self._representation_layers:
            return None
        return {"layer_0": torch.tanh(velocity)}

    def _prompt_vector(self, prompt: str) -> torch.Tensor:
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        values = [digest[index] / 127.5 - 1.0 for index in range(self._latent_dim)]
        return torch.tensor(values, dtype=torch.float32).reshape(1, self._latent_dim)

    @staticmethod
    def _teacher_scale(teacher: str) -> float:
        digest = hashlib.sha256(teacher.encode("utf-8")).digest()
        return 0.8 + digest[0] / 255.0 * 0.6
