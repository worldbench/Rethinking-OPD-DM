"""Pure ReFL helpers adapted from the official ImageReward release.

The reference implementation samples one state uniformly from the final quarter
of a diffusion trajectory, runs the prefix without gradients, predicts ``x0``
with one differentiable denoiser call, and minimizes a scaled reward hinge.  The
reward model in this project lives behind an RPC boundary, so the exact reward
VJP is represented by a detached first-order surrogate.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from torch import Tensor

IMAGEREWARD_REFL_COMMIT = "78f8051059b34fef8e0032ccb40561c23a2ddbbb"
REFL_IMPLEMENTATION_REVISION = "imagereward-truncated-prefix-logits-vjp-v1"


@dataclass(frozen=True)
class ReFLConfig:
    grad_scale: float = 1.0e-3
    hinge_margin: float = 5.0
    late_fraction: float = 0.25

    def __post_init__(self) -> None:
        if not math.isfinite(self.grad_scale) or self.grad_scale <= 0:
            raise ValueError("ReFL grad_scale must be finite and positive")
        if not math.isfinite(self.hinge_margin) or not 1 < self.hinge_margin <= 5:
            raise ValueError("ReFL logits hinge_margin must lie in (1,5]")
        if not math.isfinite(self.late_fraction) or not 0 < self.late_fraction <= 1:
            raise ValueError("ReFL late_fraction must lie in (0,1]")


def late_seed(candidate_seed: int) -> int:
    """Derive a domain-separated late-state seed from a trajectory seed."""

    if isinstance(candidate_seed, bool) or not isinstance(candidate_seed, int):
        raise TypeError("ReFL candidate seed must be an integer")
    payload = f"refl-late:{candidate_seed}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def choose_late_index(num_steps: int, late_fraction: float, seed: int) -> int:
    """Official ImageReward rule: uniform over the final trajectory fraction."""

    if num_steps <= 0 or not 0 < late_fraction <= 1:
        raise ValueError("invalid ReFL late-state request")
    late_count = max(1, math.ceil(num_steps * late_fraction))
    late_start = num_steps - late_count
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return late_start + int(torch.randint(late_count, (1,), generator=generator).item())


def refl_hinge_surrogate(
    predicted_clean: Tensor,
    reward_gradient: Tensor,
    *,
    reward: float,
    config: ReFLConfig,
) -> tuple[Tensor, dict[str, float | bool]]:
    """Return an RPC-compatible surrogate with the exact ReFL first derivative.

    For an active hinge, ``d[scale * relu(margin - reward)] / dx`` is
    ``-scale * d reward / dx``.  The detached dot product below has precisely
    that derivative while the actual scalar hinge is retained for telemetry.
    """

    if predicted_clean.shape != reward_gradient.shape:
        raise ValueError("ReFL reward gradient shape differs from predicted clean latents")
    if not torch.isfinite(predicted_clean).all() or not torch.isfinite(reward_gradient).all():
        raise ValueError("ReFL predicted clean latents and reward gradient must be finite")
    if not math.isfinite(float(reward)) or not 1 <= float(reward) <= 5:
        raise ValueError("ReFL logits reward must lie on the 1-5 scale")
    active = float(reward) < config.hinge_margin
    multiplier = -config.grad_scale if active else 0.0
    surrogate = multiplier * torch.sum(predicted_clean * reward_gradient.detach())
    hinge = config.grad_scale * max(config.hinge_margin - float(reward), 0.0)
    return surrogate, {
        "reward": float(reward),
        "hinge": hinge,
        "hinge_active": active,
        "reward_gradient_norm": float(reward_gradient.float().norm()),
    }
