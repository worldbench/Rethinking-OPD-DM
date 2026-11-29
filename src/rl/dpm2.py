"""Deterministic second-order flow DPM solver used by public DiffusionOPSD.

The formulas are an independent, minimal transcription of the Apache-2.0
``worldbench/DiffusionOPSD`` solver at commit
``9c4c48cdfe5c3fa712d32957345d75fae9295696``.  Keeping the implementation
local lets conditioned rollouts use the paper's solver without importing the
upstream training package.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class DPM2State:
    """Two-entry history of predicted clean samples."""

    model_outputs: list[Tensor | None] = field(default_factory=lambda: [None, None])
    lower_order_nums: int = 0

    def update(self, value: Tensor) -> None:
        self.model_outputs[0] = self.model_outputs[1]
        self.model_outputs[1] = value
        self.lower_order_nums = min(self.lower_order_nums + 1, 2)


def _alpha_sigma(sigma: Tensor) -> tuple[Tensor, Tensor]:
    return 1 - sigma, sigma


def _ddim_zero(clean: Tensor, sample: Tensor, sigmas: Tensor, index: int) -> Tensor:
    """Public solver's eta=0 DDIM expression, including operation ordering."""

    sigma_t, sigma_s = sigmas[index + 1], sigmas[index]
    std_dev_t = 0.0 * sigma_t
    dt_sqrt = torch.sqrt(
        1.0
        - sigma_t**2
        * (1 - sigma_s) ** 2
        / (sigma_s**2 * (1 - sigma_t) ** 2)
    )
    rho_t = std_dev_t * dt_sqrt
    noise = (sample - (1 - sigma_s) * clean) / sigma_s
    return (1 - sigma_t) * clean + torch.sqrt(sigma_t**2 - rho_t**2) * noise


def _first_order(clean: Tensor, sample: Tensor, sigmas: Tensor, index: int) -> Tensor:
    sigma_t, sigma_s = sigmas[index + 1], sigmas[index]
    alpha_t, sigma_t = _alpha_sigma(sigma_t)
    alpha_s, sigma_s = _alpha_sigma(sigma_s)
    h = (torch.log(alpha_t) - torch.log(sigma_t)) - (
        torch.log(alpha_s) - torch.log(sigma_s)
    )
    return (sigma_t / sigma_s) * sample - alpha_t * (torch.exp(-h) - 1) * clean


def _second_order(
    previous: Tensor,
    current: Tensor,
    sample: Tensor,
    sigmas: Tensor,
    index: int,
) -> Tensor:
    sigma_t, sigma_s0, sigma_s1 = sigmas[index + 1], sigmas[index], sigmas[index - 1]
    alpha_t, sigma_t = _alpha_sigma(sigma_t)
    alpha_s0, sigma_s0 = _alpha_sigma(sigma_s0)
    alpha_s1, sigma_s1 = _alpha_sigma(sigma_s1)
    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
    lambda_s1 = torch.log(alpha_s1) - torch.log(sigma_s1)
    h, h0 = lambda_t - lambda_s0, lambda_s0 - lambda_s1
    d1 = (1.0 / (h0 / h)) * (current - previous)
    return (
        (sigma_t / sigma_s0) * sample
        - alpha_t * (torch.exp(-h) - 1.0) * current
        - 0.5 * alpha_t * (torch.exp(-h) - 1.0) * d1
    )


def dpm2_step(
    velocity: Tensor,
    sample: Tensor,
    *,
    index: int,
    sigmas: Tensor,
    state: DPM2State,
) -> Tensor:
    """Advance one exact public-recipe DPM2 step and preserve input dtype."""

    if sigmas.ndim != 1 or len(sigmas) < 2 or not 0 <= index < len(sigmas) - 1:
        raise ValueError("DPM2 index/sigma schedule is invalid")
    if velocity.shape != sample.shape or not torch.isfinite(velocity).all():
        raise ValueError("DPM2 velocity must be finite and match the latent shape")
    dtype = sample.dtype
    work_sigmas = sigmas.to(device=sample.device, dtype=torch.float64)
    clean = sample.float() - work_sigmas[index].float() * velocity.float()
    previous = state.model_outputs[1]
    lower_order_final = index == len(sigmas) - 2
    lower_order_second = index == len(sigmas) - 3 and len(sigmas) - 1 < 15
    if previous is None or lower_order_final:
        # The public solver uses its deterministic DDIM expression for the
        # first and final steps (rather than the algebraically equivalent
        # simplified expression) to preserve its exact numerical trajectory.
        updated = _ddim_zero(clean, sample.float(), work_sigmas, index)
    elif state.lower_order_nums < 2 or lower_order_second:
        updated = _second_order(previous, clean, sample.float(), work_sigmas, index)
    else:  # DPM2 never reaches a higher-order branch.
        updated = _second_order(previous, clean, sample.float(), work_sigmas, index)
    state.update(clean.detach())
    if not torch.isfinite(updated).all():
        raise RuntimeError("DPM2 produced non-finite latents")
    return updated.to(dtype=dtype)
