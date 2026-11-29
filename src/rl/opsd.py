"""Canonical OPSD target replacement, independent of models and rollout storage.

Parity reference: DiffusionOPSD/public/config/opsd_defaults.py and
scripts/train_opsd_ri_sd3.py (_opa_tr_step and the ``if ri_opa`` loss block).
Callers must capture a *real old-policy rollout state before its solver step*,
not forward-noise an endpoint. Only the target latent is optimized; source/ref
images and conditioning belong to a fixed, detached reward-callback closure.
No full-rollout autograd graph or candidate collage is constructed here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

_GRAD_EPS = 1.0e-12
_FIT_EPS = 1.0e-5


@dataclass(frozen=True)
class OPSDConfig:
    """Paper defaults; margin is inactive because canonical certification is off."""

    rho: float = 0.10
    n_ascent: int = 2
    eta: float = 1.0
    query_sigma: float = 0.278
    margin: float = 0.005
    mini_batch_size: int = 6
    dual_negative: bool = True
    curvature_mode: str = "dual"

    def __post_init__(self) -> None:
        for name in ("rho", "eta", "margin"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"OPSD {name} must be finite and nonnegative")
        if not math.isfinite(self.query_sigma) or not 0 < self.query_sigma <= 1:
            raise ValueError("OPSD query_sigma must lie in (0, 1]")
        if isinstance(self.n_ascent, bool) or not isinstance(self.n_ascent, int):
            raise TypeError("OPSD n_ascent must be a nonnegative integer")
        if self.n_ascent < 0 or self.mini_batch_size < 1:
            raise ValueError("OPSD n_ascent must be nonnegative and mini_batch_size positive")
        if self.curvature_mode not in {
            "dual",
            "dominant_branch",
            "negative_branch",
            "positive_branch",
            "reflected_positive",
        }:
            raise ValueError(
                "OPSD curvature_mode must be dual, dominant_branch, negative_branch, "
                "positive_branch, or reflected_positive"
            )
        if self.curvature_mode != "dual" and self.n_ascent != 2:
            raise ValueError("single-curvature-branch OPSD requires exactly two ascent steps")

    @classmethod
    def for_backbone(cls, backbone: str, **overrides: object) -> OPSDConfig:
        key = backbone.lower().replace("-", "").replace("_", "")
        if key in {"sd35", "sd35m", "sd3", "sd35medium", "sd3.5m", "sd3.5medium"}:
            sigma = 0.278
        elif key in {"zimage", "zimg", "zimageturbo"}:
            sigma = 0.273
        else:
            raise ValueError(f"Unknown OPSD backbone: {backbone}")
        return cls(**{"query_sigma": sigma, **overrides})


@dataclass(frozen=True)
class OPSDTargets:
    """Detached target-only clean-latent anchors and bounded dual targets."""

    anchor: Tensor
    positive: Tensor
    negative: Tensor
    budget: Tensor
    first_gradient_norm: Tensor
    gradient_evaluations: int
    curvature_branch: Tensor | None = None


def _finite_tensor(name: str, value: Tensor) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains nonfinite values")


def _latent(name: str, value: Tensor) -> None:
    _finite_tensor(name, value)
    if value.ndim < 2 or value.shape[0] == 0 or value.numel() == 0:
        raise ValueError(f"{name} must contain a nonempty batch of target-only latents")


def _sigma(sigma: float | Tensor, like: Tensor) -> Tensor:
    value = torch.as_tensor(sigma, device=like.device, dtype=torch.float32).detach()
    _finite_tensor("query_sigma", value)
    if value.numel() == 1:
        value = value.reshape(1).expand(like.shape[0])
    elif value.shape not in {(like.shape[0],), (like.shape[0], 1)}:
        raise ValueError("query_sigma must be scalar or contain one value per target")
    if not ((value > 0) & (value <= 1)).all():
        raise ValueError("query_sigma must lie in (0, 1]")
    return value.reshape(like.shape[0], *([1] * (like.ndim - 1)))


def select_query_index(
    rollout_sigmas: Tensor, *, num_states: int, query_sigma: float = 0.278
) -> int:
    """Official nearest live-rollout sigma, with k>=1 (not a training-grid index).

    ``num_states`` excludes any terminal zero-sigma endpoint. Capture only this
    state's target latent plus its native timestep; no full trajectory is needed.
    This helper never generates a noisy state or changes the inference schedule.
    """
    _finite_tensor("rollout_sigmas", rollout_sigmas)
    if rollout_sigmas.ndim != 1 or num_states < 2 or num_states > len(rollout_sigmas):
        raise ValueError("rollout schedule must provide at least two nonterminal states")
    active = rollout_sigmas[:num_states].detach()
    if not ((active > 0) & (active <= 1)).all():
        raise ValueError("num_states must exclude terminal/invalid rollout sigmas")
    if not (active[:-1] >= active[1:]).all():
        raise ValueError("rollout sigmas must be monotonically decreasing")
    if not math.isfinite(query_sigma) or not 0 < query_sigma <= 1:
        raise ValueError("requested query_sigma must lie in (0, 1]")
    return max(1, int((active.float() - query_sigma).abs().argmin().item()))


def _norm(value: Tensor) -> Tensor:
    return value.flatten(1).norm(dim=1).reshape(value.shape[0], *([1] * (value.ndim - 1)))


def _local_gradient(
    anchor: Tensor,
    reward_fn: Callable[[Tensor], Tensor] | None,
    reward_gradient_fn: Callable[[Tensor], Tensor] | None,
) -> Tensor:
    # enable_grad supports callers running rollout in no_grad, not inference_mode.
    # Each iteration gets a fresh leaf; autograd.grad never accumulates reward,
    # VAE, conditioning, old-policy, or source/reference parameter gradients.
    with torch.enable_grad():
        local = anchor.detach().clone().requires_grad_(True)
        if reward_gradient_fn is not None:
            gradient = reward_gradient_fn(local)
        else:
            assert reward_fn is not None
            rewards = reward_fn(local)
            _finite_tensor("pointwise reward", rewards)
            if rewards.shape != (local.shape[0],):
                raise ValueError("reward_fn must return one pointwise reward per target, shape [B]")
            if not rewards.requires_grad:
                raise ValueError("reward_fn detached the image/latent gradient path")
            try:
                (gradient,) = torch.autograd.grad(rewards.sum(), local, create_graph=False)
            except RuntimeError as error:
                raise ValueError(
                    "reward_fn has no differentiable path to target latents"
                ) from error
    _finite_tensor("reward gradient", gradient)
    if gradient.shape != anchor.shape or gradient.device != anchor.device:
        raise ValueError("reward gradient must match target-latent shape and device")
    return gradient.detach().float()


def build_opsd_targets(
    *,
    query_latents: Tensor,
    old_velocity: Tensor,
    query_sigma: float | Tensor,
    config: OPSDConfig | None = None,
    reward_fn: Callable[[Tensor], Tensor] | None = None,
    reward_gradient_fn: Callable[[Tensor], Tensor] | None = None,
    branch_weights: Tensor | None = None,
    synchronize_failure: Callable[[str | None], None] | None = None,
) -> OPSDTargets:
    """Build y± from y0=z_q-sigma_q*v_old using bounded reward-gradient steps.

    Exactly one callback is required. ``reward_fn`` permits a differentiable VAE
    followed by a frozen pointwise image scorer. ``reward_gradient_fn`` instead
    returns dR/d(target latent), e.g. remote image gradients chained through a
    local VAE VJP. It must evaluate the *passed current leaf*, never a cached
    endpoint or off-policy synthetic state. Fixed refs must not be concatenated
    into query_latents; they stay detached in the callback's condition closure.

    Canonical n_ascent=2 uses three gradient evaluations: shared first gradient,
    then separate ascent/descent gradients. Single-curvature-branch modes are
    isolated speed diagnostics. Fixed/dominant modes spend one second gradient
    on one branch and leave the other at its first half-step. Reflected-positive
    evaluates the positive half-step and estimates the negative-half-step
    gradient as 2*g(anchor)-g(positive), preserving both refinements exactly for
    affine gradient fields. All use two rather than three gradient evaluations.
    No certification, KL or aux loss.
    ``mini_batch_size`` is a caller-side memory limit, not an internal batch split
    (the callback owns prompt/source/reference alignment).
    Optional ``synchronize_failure`` propagates a local validation failure at
    identical stage boundaries on all ranks, before the next gradient callback.
    It must raise on *every* rank if any rank supplied an error. This does not
    change the mathematics or the fixed number of reward-gradient evaluations.
    """
    def stage(operation, *args):
        if synchronize_failure is None:
            return operation(*args)
        result, error = None, None
        try:
            result = operation(*args)
        except Exception as exception:  # noqa: BLE001 -- synchronize all ranks before next RPC
            error = f"{type(exception).__name__}: {exception}"
        synchronize_failure(error)
        return result

    config = config or OPSDConfig()

    def initialize():
        if (reward_fn is None) == (reward_gradient_fn is None):
            raise ValueError("provide exactly one of reward_fn and reward_gradient_fn")
        _latent("query_latents", query_latents)
        _latent("old_velocity", old_velocity)
        if old_velocity.shape != query_latents.shape or old_velocity.device != query_latents.device:
            raise ValueError("old_velocity must match target-only query_latents shape/device")
        anchor = (
            query_latents.detach().float()
            - _sigma(query_sigma, query_latents) * old_velocity.detach().float()
        ).detach()
        _finite_tensor("clean anchor", anchor)
        radius = config.rho * _norm(anchor)
        length = config.eta * radius / max(config.n_ascent, 1)
        _finite_tensor("target radius", radius)
        _finite_tensor("target step length", length)
        return anchor, radius, length

    x0, budget, step_len = stage(initialize)
    first = torch.zeros_like(x0)
    if config.n_ascent:
        first = stage(_local_gradient, x0, reward_fn, reward_gradient_fn)

    def project(value, gradient, direction):
        gradient_norm = _norm(gradient)
        _finite_tensor("reward gradient norm", gradient_norm)
        value = value.detach() + direction * step_len * (gradient / (gradient_norm + _GRAD_EPS))
        delta = value - x0
        value = (x0 + delta * (budget / (_norm(delta) + _GRAD_EPS)).clamp(max=1)).detach()
        _finite_tensor("refined clean target", value)
        return value

    def refine(direction: float) -> Tensor:
        value = x0.clone()
        for index in range(config.n_ascent):
            gradient = (
                first
                if index == 0
                else stage(_local_gradient, value, reward_fn, reward_gradient_fn)
            )
            value = stage(project, value, gradient, direction)
        return value.detach()

    curvature_branch = None
    if config.curvature_mode != "dual":
        def validate_branch_weights():
            if config.curvature_mode == "reflected_positive":
                if branch_weights is not None:
                    raise ValueError("reflected OPSD does not accept branch_weights")
                return torch.ones(x0.shape[0], device=x0.device, dtype=torch.bool)
            if config.curvature_mode == "negative_branch":
                if branch_weights is not None:
                    raise ValueError("fixed-branch OPSD does not accept branch_weights")
                return torch.zeros(x0.shape[0], device=x0.device, dtype=torch.bool)
            if config.curvature_mode == "positive_branch":
                if branch_weights is not None:
                    raise ValueError("fixed-branch OPSD does not accept branch_weights")
                return torch.ones(x0.shape[0], device=x0.device, dtype=torch.bool)
            if branch_weights is None:
                raise ValueError("dominant-branch OPSD requires branch_weights")
            _finite_tensor("OPSD branch weights", branch_weights)
            if branch_weights.shape not in {(x0.shape[0],), (x0.shape[0], 1)}:
                raise ValueError("OPSD branch weights require one value per target")
            weights = branch_weights.detach().reshape(x0.shape[0]).to(
                device=x0.device, dtype=torch.float32
            )
            if not ((weights >= 0) & (weights <= 1)).all():
                raise ValueError("OPSD branch weights must lie in [0,1]")
            return weights >= 0.5

        dominant_positive = stage(validate_branch_weights)
        positive = stage(project, x0.clone(), first, 1.0)
        negative = stage(project, x0.clone(), first, -1.0)
        mask = dominant_positive.reshape(
            x0.shape[0], *([1] * (x0.ndim - 1))
        )
        selected = torch.where(mask, positive, negative).detach()
        second = stage(_local_gradient, selected, reward_fn, reward_gradient_fn)
        if config.curvature_mode == "reflected_positive":
            reflected = (2.0 * first - second).detach()
            stage(_finite_tensor, "reflected reward gradient", reflected)
            positive = stage(project, positive, second, 1.0)
            negative = stage(project, negative, reflected, -1.0)
        else:
            refined_positive = stage(project, positive, second, 1.0)
            refined_negative = stage(project, negative, second, -1.0)
            positive = torch.where(mask, refined_positive, positive).detach()
            negative = torch.where(mask, negative, refined_negative).detach()
        curvature_branch = dominant_positive.detach()
        gradient_evaluations = 2
    else:
        if branch_weights is not None:
            raise ValueError("branch_weights are only valid for dominant-branch OPSD")
        positive = refine(1.0)
        negative = refine(-1.0)
        gradient_evaluations = 0 if config.n_ascent == 0 else 2 * config.n_ascent - 1

    # The official code builds both targets even in its dual-neg-loss ablation.
    return OPSDTargets(
        anchor=x0,
        positive=positive,
        negative=negative,
        budget=budget.flatten().detach(),
        first_gradient_norm=_norm(first).flatten().detach(),
        gradient_evaluations=gradient_evaluations,
        curvature_branch=curvature_branch,
    )


def opsd_loss(
    *,
    current_velocity: Tensor,
    old_velocity: Tensor,
    query_latents: Tensor,
    query_sigma: float | Tensor,
    targets: OPSDTargets,
    beta: float,
    adv_clip_max: float = 5.0,
    advantages: Tensor | None = None,
    optimality: Tensor | None = None,
    dual_negative: bool = True,
    endpoint_target: Tensor | None = None,
    target_mode: str = "replace",
    aux_lambda: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Single-query finite-fitting loss; only current_velocity receives gradients.

    Pass either official normalized advantages or precomputed optimality r in
    [0,1], not both. The latter lets B/C use identical frozen group statistics.
    Official scale is ``adv_clip_max`` (NOT 1/beta); normalizers remain detached
    FP64 mean absolute residuals, floor1e-5, without casting back to FP32.
    One loss call fits each trajectory's captured query once, not nine random t's.
    """
    if (advantages is None) == (optimality is None):
        raise ValueError("provide exactly one of advantages and optimality")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("OPSD beta must be finite and positive")
    if not math.isfinite(adv_clip_max) or adv_clip_max <= 0:
        raise ValueError("adv_clip_max must be finite and positive")
    if target_mode not in {"replace", "aux"}:
        raise ValueError("OPSD target_mode must be replace or aux")
    if not math.isfinite(aux_lambda) or aux_lambda < 0:
        raise ValueError("OPSD aux_lambda must be finite and nonnegative")
    if target_mode == "replace" and (endpoint_target is not None or aux_lambda != 0):
        raise ValueError("replace-mode OPSD does not accept an endpoint target or aux loss")
    if target_mode == "aux" and (endpoint_target is None or aux_lambda <= 0):
        raise ValueError("aux-mode OPSD requires an endpoint target and positive aux_lambda")
    _latent("current_velocity", current_velocity)
    for name, value in (
        ("old_velocity", old_velocity),
        ("query_latents", query_latents),
        ("positive target", targets.positive),
        ("negative target", targets.negative),
    ):
        _latent(name, value)
        if value.shape != current_velocity.shape or value.device != current_velocity.device:
            raise ValueError(f"{name} must match current target-velocity shape/device")
    if endpoint_target is not None:
        _latent("endpoint target", endpoint_target)
        if endpoint_target.shape != current_velocity.shape or endpoint_target.device != current_velocity.device:
            raise ValueError("endpoint target must match current target-velocity shape/device")
    batch = current_velocity.shape[0]
    weights = optimality if optimality is not None else advantages
    assert weights is not None
    _finite_tensor("optimality/advantages", weights)
    if weights.shape not in {(batch,), (batch, 1)}:
        raise ValueError("optimality/advantages must have one scalar per target")
    weights = (
        weights.detach().reshape(batch).to(device=current_velocity.device, dtype=torch.float32)
    )
    if optimality is not None and not ((weights >= 0) & (weights <= 1)).all():
        raise ValueError("optimality must lie in [0, 1]")
    if advantages is not None:
        weights = (weights.clamp(-adv_clip_max, adv_clip_max) / adv_clip_max / 2 + 0.5).clamp(0, 1)
    current = current_velocity.float()
    old = old_velocity.detach().float()
    state = query_latents.detach().float()
    sigma = _sigma(query_sigma, state)
    y_pos = state - sigma * (beta * current + (1 - beta) * old)
    y_neg = state - sigma * ((1 + beta) * old - beta * current)
    target_pos, target_neg = targets.positive.detach().float(), targets.negative.detach().float()
    reduce = tuple(range(1, current.ndim))
    with torch.no_grad():
        wf_p = (
            (y_pos.double() - target_pos.double())
            .abs()
            .mean(reduce, keepdim=True)
            .clamp_min(_FIT_EPS)
        )
        wf_n = (
            (y_neg.double() - target_neg.double())
            .abs()
            .mean(reduce, keepdim=True)
            .clamp_min(_FIT_EPS)
        )
    pos_loss = ((y_pos - target_pos).square() / wf_p).mean(reduce)
    neg_loss = ((y_neg - target_neg).square() / wf_n).mean(reduce)
    if not dual_negative:
        neg_loss = neg_loss * 0.0
    reward_policy = (weights * pos_loss + (1 - weights) * neg_loss).mean() * adv_clip_max
    main_policy = reward_policy.new_zeros(())
    if target_mode == "aux":
        assert endpoint_target is not None
        endpoint = endpoint_target.detach().float()
        with torch.no_grad():
            wf_p0 = (
                (y_pos.double() - endpoint.double())
                .abs()
                .mean(reduce, keepdim=True)
                .clamp_min(_FIT_EPS)
            )
            wf_n0 = (
                (y_neg.double() - endpoint.double())
                .abs()
                .mean(reduce, keepdim=True)
                .clamp_min(_FIT_EPS)
            )
        pos_main = ((y_pos - endpoint).square() / wf_p0).mean(reduce)
        neg_main = ((y_neg - endpoint).square() / wf_n0).mean(reduce)
        if not dual_negative:
            neg_main = neg_main * 0.0
        main_policy = (
            (weights * pos_main + (1 - weights) * neg_main).mean() * adv_clip_max
        )
    policy = main_policy + aux_lambda * reward_policy if target_mode == "aux" else reward_policy
    _finite_tensor("OPSD fitting loss", policy)
    return policy, {
        "policy_loss": policy.detach(),
        "main_policy_loss": main_policy.detach(),
        "reward_target_loss": reward_policy.detach(),
        "positive_loss": pos_loss.mean().detach(),
        "negative_loss": neg_loss.mean().detach(),
        "normalizer_positive": wf_p.mean().detach(),
        "normalizer_negative": wf_n.mean().detach(),
        "total_loss": policy.detach(),
    }
