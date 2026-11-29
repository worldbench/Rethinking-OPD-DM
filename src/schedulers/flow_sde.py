"""Flow-OPD / DiffusionOPD Flow-SDE transition kernel."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.losses import gaussian_log_prob_mean


@dataclass(frozen=True)
class FlowSDETransition:
    sample: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor
    noise_scale_squared: torch.Tensor
    log_prob: torch.Tensor


def flow_sde_step(
    velocity: torch.Tensor,
    latents: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    noise_level: float,
    *,
    sigma_max_fallback: torch.Tensor,
    generator: torch.Generator | None = None,
    noise: torch.Tensor | None = None,
) -> FlowSDETransition:
    """Apply the exact Flow-SDE mean and sampled-variance equations.

    ``variance`` is the actual transition variance ``g^2 * (-delta_t)``.
    ``noise_scale_squared`` is ``g^2`` and is exposed only to reproduce the
    released Flow-OPD timestep-scaled KL proxy when explicitly requested.
    """

    if noise_level <= 0:
        raise ValueError("flow_sde_step requires noise_level > 0")
    delta_t = sigma_next.float() - sigma.float()
    if torch.any(delta_t >= 0):
        raise ValueError("Flow-SDE requires a strictly decreasing sigma schedule")
    sigma_safe = sigma.float().clamp_min(1.0e-8)
    # Match Flow-OPD's released kernel: only the exact sigma=1 boundary uses
    # sigma_max.  The tolerance belongs to numerical safety, not to the
    # schedule definition.
    denominator_sigma = torch.where(
        sigma == 1.0,
        sigma_max_fallback.float(),
        sigma_safe,
    )
    denominator = (1.0 - denominator_sigma).clamp_min(1.0e-8)
    noise_scale = float(noise_level) * torch.sqrt(sigma_safe / denominator)
    noise_scale_squared = noise_scale.square()
    mean = (
        latents.float() * (1.0 + noise_scale_squared / (2.0 * sigma_safe) * delta_t)
        + velocity.float()
        * (1.0 + noise_scale_squared * (1.0 - sigma_safe) / (2.0 * sigma_safe))
        * delta_t
    )
    variance = noise_scale_squared * (-delta_t)
    if noise is None:
        noise = torch.randn(
            latents.shape,
            # The upstream implementation promotes the transition arithmetic
            # to fp32 before sampling; using bf16 noise changes the rollout.
            dtype=velocity.float().dtype,
            device=latents.device,
            generator=generator,
        )
    sample = mean + variance.sqrt() * noise.float()
    log_prob = gaussian_log_prob_mean(sample, mean, variance)
    return FlowSDETransition(
        sample=sample,
        mean=mean,
        variance=variance,
        noise_scale_squared=noise_scale_squared,
        log_prob=log_prob,
    )
