"""Shared OPD losses."""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as functional


def velocity_mse(student_velocity: torch.Tensor, teacher_velocity: torch.Tensor) -> torch.Tensor:
    return functional.mse_loss(student_velocity.float(), teacher_velocity.detach().float())


def representation_mse(
    student_representations: Mapping[str, torch.Tensor] | None,
    teacher_representations: Mapping[str, torch.Tensor] | None,
    *,
    normalize: bool = False,
) -> torch.Tensor:
    """Average hidden-feature MSE over explicitly selected matching layers.

    Teacher features are always detached. Optional last-dimension normalization
    makes the objective closer to REPA-style directional feature alignment. In
    that mode squared error is summed over channels, then averaged over tokens.
    """

    if not student_representations or not teacher_representations:
        raise ValueError("Representation loss requires student and teacher features")
    student_keys = set(student_representations)
    teacher_keys = set(teacher_representations)
    if student_keys != teacher_keys:
        raise ValueError(
            "Student and teacher representation layers must match: "
            f"student={sorted(student_keys)} teacher={sorted(teacher_keys)}"
        )

    losses: list[torch.Tensor] = []
    for layer in sorted(student_keys):
        student = student_representations[layer].float()
        teacher = teacher_representations[layer].detach().float()
        if student.shape != teacher.shape:
            raise ValueError(
                f"Representation shape mismatch at {layer!r}: "
                f"student={tuple(student.shape)} teacher={tuple(teacher.shape)}"
            )
        if normalize:
            student = functional.normalize(student, dim=-1)
            teacher = functional.normalize(teacher, dim=-1)
            # Sum over feature channels so normalized alignment remains O(1)
            # instead of being diluted by the hidden width.
            losses.append((student - teacher).square().sum(dim=-1).mean())
        else:
            losses.append(functional.mse_loss(student, teacher))
    return torch.stack(losses).mean()


def gaussian_mean_kl(
    student_mean: torch.Tensor,
    teacher_mean: torch.Tensor,
    variance: torch.Tensor | None,
    *,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Per-coordinate equal-covariance Gaussian KL, averaged over all dimensions.

    Deterministic transitions use the DiffusionOPD half-squared mean-matching
    surrogate; a true KL between unequal Dirac transitions is not finite.
    """

    return gaussian_mean_kl_per_sample(
        student_mean,
        teacher_mean,
        variance,
        epsilon=epsilon,
    ).mean()


def gaussian_mean_kl_per_sample(
    student_mean: torch.Tensor,
    teacher_mean: torch.Tensor,
    variance: torch.Tensor | None,
    *,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Equal-covariance mean KL reduced per batch item, never across batch."""

    squared = (student_mean.float() - teacher_mean.detach().float()).square()
    if squared.ndim == 0:
        squared = squared.reshape(1, 1)
    elif squared.ndim == 1:
        squared = squared.unsqueeze(0)
    if variance is None:
        per_coordinate = 0.5 * squared
    else:
        safe_variance = _expand_batch_parameter(
            variance.detach().float().clamp_min(epsilon), squared.ndim
        )
        per_coordinate = squared / (2.0 * safe_variance)
    return per_coordinate.reshape(per_coordinate.shape[0], -1).mean(dim=1)


def gaussian_log_prob_mean(
    sample: torch.Tensor,
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Mean per-coordinate Gaussian log probability for Flow-OPD PPO replay."""

    safe_variance = _expand_batch_parameter(variance.float().clamp_min(epsilon), sample.ndim)
    log_two_pi = torch.log(torch.tensor(2.0 * torch.pi, device=mean.device))
    per_coordinate = (
        -(sample.float() - mean.float()).square() / (2.0 * safe_variance)
        - 0.5 * torch.log(safe_variance)
        - 0.5 * log_two_pi
    )
    return per_coordinate.reshape(per_coordinate.shape[0], -1).mean(dim=1)


def _expand_batch_parameter(parameter: torch.Tensor, target_ndim: int) -> torch.Tensor:
    while parameter.ndim < target_ndim:
        parameter = parameter.unsqueeze(-1)
    return parameter
