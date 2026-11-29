"""PrefixOPD: task-asymmetric prefix on-policy distillation with mild target extrapolation."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from src.losses import velocity_mse
from src.methods.base import (
    DistillationMethod,
    MethodContext,
    MethodResult,
    add_representation_objective,
    representation_loss_for_pair,
)
from src.sampling import fixed_progress_indices, sample_query_indices


def route_query_indices(route, n_states: int, options: Mapping[str, Any]) -> tuple[int, ...]:
    mixture = (options.get("route_query_mixtures") or {}).get(route.name)
    if mixture is not None:
        fixed_indices = fixed_progress_indices(n_states, tuple(mixture["progresses"]))
        sampled = sample_query_indices(n_states, int(mixture.get("k", 1)), str(mixture["bias"]))
        return tuple(sorted(set(fixed_indices) | set(sampled)))
    fixed = (options.get("route_query_progresses") or {}).get(route.name)
    if fixed is not None:
        return fixed_progress_indices(n_states, tuple(fixed))
    query_count = int(route.query_k if route.query_k is not None else options.get("k", 1))
    bias = str(route.query_bias or options.get("query_bias", "low_t"))
    return sample_query_indices(n_states, query_count, bias)


class PrefixOPDMethod(DistillationMethod):
    def __init__(self) -> None:
        self._planned: deque[tuple[object, int, tuple[int, ...]]] = deque()

    def plan_rollout(self, *, sample, route, n_states: int, options: Mapping[str, Any]) -> int:
        indices = route_query_indices(route, int(n_states), options)
        self._planned.append((sample, int(n_states), indices))
        return max(indices)

    def compute(self, context: MethodContext) -> MethodResult:
        if not self._planned:
            raise RuntimeError("PrefixOPD requires plan_rollout before compute")
        planned_sample, n_states, indices = self._planned.popleft()
        if planned_sample is not context.sample:
            raise RuntimeError("PrefixOPD plan belongs to a different sample")
        if len(context.trajectory) != max(indices) + 1:
            raise RuntimeError(
                f"PrefixOPD expected a prefix of {max(indices) + 1} states, "
                f"got {len(context.trajectory)}"
            )
        alpha = float((context.options.get("route_extrapolation") or {}).get(context.route.name, 0.0))
        reference = context.options.get("extrapolation_reference")
        if isinstance(reference, Mapping):
            reference = reference.get(context.route.name)
        if alpha and not reference:
            raise ValueError("route_extrapolation requires extrapolation_reference")

        losses = []
        representation_losses = []
        advantage_rms = []
        alphas = []
        for index in indices:
            state = context.trajectory[index]
            if state.step_index != index:
                raise RuntimeError("PrefixOPD prefix state index mismatch")
            student = context.backend.student_field(state, context.sample)
            teacher = context.backend.teacher_field(context.route.teacher, state, context.sample)
            target = teacher.velocity
            if alpha:
                anchor = context.backend.teacher_field(str(reference), state, context.sample)
                advantage = teacher.velocity.detach().float() - anchor.velocity.detach().float()
                target = teacher.velocity.detach().float() + alpha * advantage
                advantage_rms.append(float(advantage.square().mean().sqrt()))
            velocity_term = velocity_mse(student.velocity, target)
            losses.append(velocity_term)
            alphas.append(alpha)
            representation_loss = representation_loss_for_pair(context, student, teacher)
            if representation_loss is not None:
                representation_losses.append(representation_loss)

        velocity_loss = sum(losses) / len(losses)
        loss, representation_metrics = add_representation_objective(
            velocity_loss, representation_losses, context
        )
        extrapolation_metrics = (
            {
                "extrapolation_alpha": sum(alphas) / len(alphas),
                "anchor_forward_count": float(len(advantage_rms)),
                "teacher_advantage_velocity_rms": sum(advantage_rms) / len(advantage_rms),
            }
            if advantage_rms
            else {}
        )
        return MethodResult(
            loss=loss,
            metrics=MappingProxyType(
                {
                    "velocity_mse": float(velocity_loss.detach()),
                    "query_count": float(len(indices)),
                    "teacher_forward_count": float(len(indices)),
                    **extrapolation_metrics,
                    "query_index_min": float(min(indices)),
                    "query_index_max": float(max(indices)),
                    "rollout_states": float(len(context.trajectory)),
                    "rollout_fraction": float(len(context.trajectory)) / float(n_states),
                    **representation_metrics,
                    "total_loss": float(loss.detach()),
                }
            ),
            queried_indices=indices,
        )
