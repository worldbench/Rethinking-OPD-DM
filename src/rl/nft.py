"""Pure DiffusionNFT math with no model, I/O or distributed side effects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


def official_old_policy_decay(step: int) -> float:
    """Pinned DiffusionNFT type-1 behavior-policy schedule."""

    if step < 0:
        raise ValueError("old-policy schedule step cannot be negative")
    return min(float(step) * 0.001, 0.5)


def official_current_policy_ema_decay(step: int) -> float:
    """Pinned flow-GRPO current-policy EMA warmup capped at 0.9."""

    if step < 0:
        raise ValueError("current-policy EMA schedule step cannot be negative")
    return min((1.0 + float(step)) / (10.0 + float(step)), 0.9)


@dataclass
class RunningMoments:
    """Checkpointable Welford accumulator for the global advantage stream."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values: Tensor) -> None:
        for value in values.detach().double().flatten().cpu().tolist():
            self.count += 1
            delta = value - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (value - self.mean)

    @property
    def variance(self) -> float:
        return self.m2 / max(self.count - 1, 1)

    @property
    def std(self) -> float:
        return self.variance**0.5

    def state_dict(self) -> dict[str, Any]:
        return {"count": self.count, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, value: dict[str, Any]) -> None:
        self.count = int(value["count"])
        self.mean = float(value["mean"])
        self.m2 = float(value["m2"])


def group_optimality(
    rewards: Tensor,
    running: RunningMoments,
    *,
    eps: float = 1.0e-6,
) -> tuple[Tensor, Tensor, bool]:
    """Center a complete K-group, update global scale, and map to [0, 1]."""
    if rewards.ndim != 1 or rewards.numel() < 2:
        raise ValueError("rewards must be one complete one-dimensional K-group")
    if not torch.isfinite(rewards).all():
        raise ValueError("reward groups cannot contain invalid or missing values")
    advantages = rewards - rewards.mean()
    zero_std = bool(torch.allclose(advantages, torch.zeros_like(advantages)))
    running.update(advantages)
    scale = max(running.std, eps)
    scaled = torch.clamp(advantages / scale, -1.0, 1.0)
    optimality = 0.5 + 0.5 * scaled
    return advantages, optimality, zero_std


def official_global_advantages(
    reward_groups: list[Tensor] | tuple[Tensor, ...], *, eps: float = 1.0e-4
) -> tuple[Tensor, ...]:
    """Match the public tracker's per-prompt centering and update-global scale.

    The released SD3.5 configuration sets ``sample.global_std=True``.  It centers
    every K-sample prompt group independently, but divides every group by the
    population standard deviation of *all raw rewards in the outer update*.
    Consequently this cannot be computed correctly one streaming group at a time.
    """

    if not reward_groups:
        raise ValueError("official advantages require at least one reward group")
    groups = tuple(reward_groups)
    for rewards in groups:
        if rewards.ndim != 1 or rewards.numel() < 2 or not torch.isfinite(rewards).all():
            raise ValueError("reward groups must be finite complete one-dimensional K-groups")
    flat = torch.cat(groups)
    scale = flat.std(unbiased=False) + eps
    return tuple((rewards - rewards.mean()) / scale for rewards in groups)


def implicit_velocities(current: Tensor, old: Tensor, beta: float) -> tuple[Tensor, Tensor]:
    if beta <= 0:
        raise ValueError("DiffusionNFT beta must be positive")
    positive = beta * current + (1.0 - beta) * old.detach()
    negative = (1.0 + beta) * old.detach() - beta * current
    return positive, negative


def adaptive_x0_loss(predicted_x0: Tensor, clean_x0: Tensor, eps: float = 1.0e-5) -> Tensor:
    if predicted_x0.shape != clean_x0.shape:
        raise ValueError("predicted and clean x0 tensors must have identical shapes")
    reduce = tuple(range(1, clean_x0.ndim))
    with torch.no_grad():
        weight = (predicted_x0.double() - clean_x0.double()).abs().mean(dim=reduce, keepdim=True)
        weight = weight.clamp_min(eps).to(predicted_x0.dtype)
    return ((predicted_x0 - clean_x0).square() / weight).mean(dim=reduce)


def nft_loss(
    *,
    current_velocity: Tensor,
    old_velocity: Tensor,
    reference_velocity: Tensor,
    noisy_latents: Tensor,
    clean_latents: Tensor,
    timesteps: Tensor,
    optimality: Tensor,
    beta: float,
    kl_weight: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Official positive/negative objective plus frozen-reference constraint.

    The canonical flow convention is ``x_t=(1-t)*x0+t*noise`` and therefore
    ``x0=x_t-t*v``. Backbone adapters must convert raw predictions into this
    canonical velocity before calling this function.
    """
    if current_velocity.shape != noisy_latents.shape:
        raise ValueError("velocity and latent shapes must match")
    if (
        old_velocity.shape != current_velocity.shape
        or reference_velocity.shape != current_velocity.shape
    ):
        raise ValueError("current, old and reference velocity shapes must match")
    batch = current_velocity.shape[0]
    if timesteps.shape not in {(batch,), (batch, 1)}:
        raise ValueError("timesteps must contain one value per sample")
    if optimality.shape not in {(batch,), (batch, 1)}:
        raise ValueError("optimality must contain one value per sample")
    t = timesteps.reshape(batch, *([1] * (noisy_latents.ndim - 1))).to(noisy_latents)
    r = optimality.reshape(batch).to(noisy_latents).clamp(0, 1)
    positive, negative = implicit_velocities(current_velocity, old_velocity, beta)
    positive_x0 = noisy_latents - t * positive
    negative_x0 = noisy_latents - t * negative
    positive_loss = adaptive_x0_loss(positive_x0, clean_latents)
    negative_loss = adaptive_x0_loss(negative_x0, clean_latents)
    policy_per_sample = (r * positive_loss + (1.0 - r) * negative_loss) / beta
    reduce = tuple(range(1, current_velocity.ndim))
    reference_kl = (current_velocity - reference_velocity.detach()).square().mean(dim=reduce)
    total = policy_per_sample.mean() + float(kl_weight) * reference_kl.mean()
    return total, {
        "policy_loss": policy_per_sample.mean().detach(),
        "positive_loss": positive_loss.mean().detach(),
        "negative_loss": negative_loss.mean().detach(),
        "reference_kl": reference_kl.mean().detach(),
        "total_loss": total.detach(),
    }


@torch.no_grad()
def soft_update_(
    old_parameters: list[Tensor], current_parameters: list[Tensor], decay: float
) -> None:
    if len(old_parameters) != len(current_parameters):
        raise ValueError("old/current parameter lists have different lengths")
    if not 0 <= decay <= 1:
        raise ValueError("EMA decay must be in [0, 1]")
    for old, current in zip(old_parameters, current_parameters, strict=True):
        old.mul_(decay).add_(current, alpha=1.0 - decay)
