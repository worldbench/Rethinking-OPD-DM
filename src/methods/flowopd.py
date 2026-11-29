"""Flow-OPD dense teacher matching with manifold-anchor regularization."""

from __future__ import annotations

from types import MappingProxyType

import torch

from src.losses import (
    gaussian_log_prob_mean,
    gaussian_mean_kl,
    gaussian_mean_kl_per_sample,
)
from src.methods.base import (
    DistillationMethod,
    MethodContext,
    MethodResult,
    add_representation_objective,
    dense_prefix_indices,
    representation_loss_for_pair,
)


class FlowOPDMethod(DistillationMethod):
    """Teacher transition KL plus optional task-agnostic manifold anchor.

    This implements Flow-OPD's reusable OPD core. Reward-model training of the
    specialist teachers is deliberately outside this distillation stage.
    """

    def loss_reduction(self, context: MethodContext) -> str:
        del context
        # Flow-OPD samples/averages timestep terms (and rollout groups) for an
        # optimizer update; unlike DiffusionOPD, it does not sum an entire
        # trajectory into one oversized gradient.
        return "mean"

    def term_count(self, context: MethodContext) -> int:
        fraction = float(context.options.get("timestep_fraction", 1.0))
        return len(dense_prefix_indices(len(context.trajectory), fraction))

    def compute_terms(self, context: MethodContext):
        fraction = float(context.options.get("timestep_fraction", 1.0))
        mar_weight = float(
            context.options.get("mar_weight", context.options.get("beta", 0.0))
        )
        objective = _objective(context)
        if objective not in {"ppo", "gkd", "direct"}:
            raise ValueError("FlowOPD objective must be 'ppo', 'gkd', or 'direct'")
        indices = dense_prefix_indices(len(context.trajectory), fraction)
        for index in indices:
            state = context.trajectory[index]
            student = context.backend.student_field(state, context.sample)
            teacher = context.backend.teacher_field(
                context.route.teacher, state, context.sample
            )
            distance_variance = _teacher_distance_variance(
                context, state, student.transition_variance
            )
            advantage_distance = gaussian_mean_kl_per_sample(
                student.transition_mean,
                teacher.transition_mean,
                distance_variance,
            )
            teacher_loss = advantage_distance.mean()
            representation_loss = representation_loss_for_pair(context, student, teacher)

            if objective == "direct":
                policy_loss = _direct_velocity_loss(state, student, teacher)
            elif objective == "ppo":
                if student.transition_variance is None:
                    raise ValueError("FlowOPD PPO objective requires stochastic transitions")
                extras = state.extras or {}
                old_log_prob = extras.get("old_log_prob")
                if old_log_prob is None:
                    raise ValueError(
                        "FlowOPD PPO objective requires old_log_prob in trajectory state"
                    )
                current_log_prob = gaussian_log_prob_mean(
                    state.next_latents,
                    student.transition_mean,
                    student.transition_variance,
                )
                log_ratio_clip = context.options.get("log_ratio_clip")
                log_ratio = current_log_prob - old_log_prob.detach()
                if log_ratio_clip is not None:
                    log_ratio_clip = float(log_ratio_clip)
                    if log_ratio_clip <= 0:
                        raise ValueError("FlowOPD log_ratio_clip must be positive")
                    log_ratio = torch.clamp(log_ratio, -log_ratio_clip, log_ratio_clip)
                ratio = torch.exp(log_ratio)
                clip_range = float(context.options.get("clip_range", 1.0e-4))
                kl_scale = float(context.options.get("kl_scale", -1.0))
                advantage_clip = float(
                    context.options.get(
                        "advantage_clip", context.options.get("adv_clip_max", 5.0)
                    )
                )
                if clip_range < 0:
                    raise ValueError("FlowOPD clip_range must be non-negative")
                if advantage_clip <= 0:
                    raise ValueError("FlowOPD advantage_clip must be positive")
                advantage = torch.clamp(
                    kl_scale * advantage_distance.detach(),
                    -advantage_clip,
                    advantage_clip,
                )
                unclipped = -advantage * ratio
                clipped = -advantage * torch.clamp(
                    ratio, 1.0 - clip_range, 1.0 + clip_range
                )
                policy_loss = torch.maximum(unclipped, clipped).mean()
            else:
                policy_loss = teacher_loss

            if mar_weight > 0:
                if not context.route.anchor_teacher:
                    raise ValueError("FlowOPD mar_weight > 0 requires route.anchor_teacher")
                anchor = (
                    teacher
                    if context.route.anchor_teacher == context.route.teacher
                    else context.backend.teacher_field(
                        context.route.anchor_teacher, state, context.sample
                    )
                )
                anchor_loss = (
                    _direct_velocity_loss(state, student, anchor)
                    if objective == "direct"
                    else gaussian_mean_kl(
                        student.transition_mean,
                        anchor.transition_mean,
                        distance_variance,
                    )
                )
            else:
                anchor_loss = teacher_loss.detach() * 0.0

            primary_loss = policy_loss + mar_weight * anchor_loss
            loss, representation_metrics = add_representation_objective(
                primary_loss,
                [representation_loss] if representation_loss is not None else [],
                context,
                reduction="mean",
            )
            yield MethodResult(
                loss=loss,
                metrics=MappingProxyType(
                    {
                        "teacher_kl": float(teacher_loss.detach()),
                        "mar_kl": float(anchor_loss.detach()),
                        "policy_loss": float(policy_loss.detach()),
                        **representation_metrics,
                        "total_loss": float(loss.detach()),
                    }
                ),
                queried_indices=(index,),
            )

    def compute(self, context: MethodContext) -> MethodResult:
        fraction = float(context.options.get("timestep_fraction", 1.0))
        mar_weight = float(
            context.options.get("mar_weight", context.options.get("beta", 0.0))
        )
        objective = _objective(context)
        if objective not in {"ppo", "gkd", "direct"}:
            raise ValueError("FlowOPD objective must be 'ppo', 'gkd', or 'direct'")
        indices = dense_prefix_indices(len(context.trajectory), fraction)

        teacher_losses: list[torch.Tensor] = []
        anchor_losses: list[torch.Tensor] = []
        policy_losses: list[torch.Tensor] = []
        representation_losses: list[torch.Tensor] = []
        for index in indices:
            state = context.trajectory[index]
            student = context.backend.student_field(state, context.sample)
            teacher = context.backend.teacher_field(context.route.teacher, state, context.sample)
            distance_variance = _teacher_distance_variance(
                context, state, student.transition_variance
            )
            teacher_advantage_distance = gaussian_mean_kl_per_sample(
                student.transition_mean,
                teacher.transition_mean,
                distance_variance,
            )
            teacher_distance = teacher_advantage_distance.mean()
            teacher_losses.append(teacher_distance)
            representation_loss = representation_loss_for_pair(context, student, teacher)
            if representation_loss is not None:
                representation_losses.append(representation_loss)
            if objective == "direct":
                policy_losses.append(_direct_velocity_loss(state, student, teacher))
            elif objective == "ppo":
                if student.transition_variance is None:
                    raise ValueError("FlowOPD PPO objective requires stochastic transitions")
                extras = state.extras or {}
                old_log_prob = extras.get("old_log_prob")
                if old_log_prob is None:
                    raise ValueError(
                        "FlowOPD PPO objective requires old_log_prob in trajectory state"
                    )
                current_log_prob = gaussian_log_prob_mean(
                    state.next_latents,
                    student.transition_mean,
                    student.transition_variance,
                )
                log_ratio_clip = context.options.get("log_ratio_clip")
                log_ratio = current_log_prob - old_log_prob.detach()
                if log_ratio_clip is not None:
                    log_ratio_clip = float(log_ratio_clip)
                    if log_ratio_clip <= 0:
                        raise ValueError("FlowOPD log_ratio_clip must be positive")
                    log_ratio = torch.clamp(log_ratio, -log_ratio_clip, log_ratio_clip)
                ratio = torch.exp(log_ratio)
                clip_range = float(context.options.get("clip_range", 1.0e-4))
                kl_scale = float(context.options.get("kl_scale", -1.0))
                advantage_clip = float(
                    context.options.get(
                        "advantage_clip", context.options.get("adv_clip_max", 5.0)
                    )
                )
                if clip_range < 0:
                    raise ValueError("FlowOPD clip_range must be non-negative")
                if advantage_clip <= 0:
                    raise ValueError("FlowOPD advantage_clip must be positive")
                advantage = torch.clamp(
                    kl_scale * teacher_advantage_distance.detach(),
                    -advantage_clip,
                    advantage_clip,
                )
                unclipped = -advantage * ratio
                clipped = -advantage * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                policy_losses.append(torch.maximum(unclipped, clipped).mean())
            else:
                policy_losses.append(teacher_distance)
            if mar_weight > 0:
                if not context.route.anchor_teacher:
                    raise ValueError("FlowOPD mar_weight > 0 requires route.anchor_teacher")
                anchor = (
                    teacher
                    if context.route.anchor_teacher == context.route.teacher
                    else context.backend.teacher_field(
                        context.route.anchor_teacher, state, context.sample
                    )
                )
                anchor_losses.append(
                    _direct_velocity_loss(state, student, anchor)
                    if objective == "direct"
                    else gaussian_mean_kl(
                        student.transition_mean,
                        anchor.transition_mean,
                        distance_variance,
                    )
                )

        teacher_loss = sum(teacher_losses) / len(teacher_losses)
        if anchor_losses:
            anchor_loss = sum(anchor_losses) / len(anchor_losses)
        else:
            anchor_loss = teacher_loss.detach() * 0.0
        policy_loss = sum(policy_losses) / len(policy_losses) if policy_losses else teacher_loss
        primary_loss = policy_loss + mar_weight * anchor_loss
        loss, representation_metrics = add_representation_objective(
            primary_loss, representation_losses, context, reduction="mean"
        )
        metrics = MappingProxyType(
            {
                "teacher_kl": float(teacher_loss.detach()),
                "mar_kl": float(anchor_loss.detach()),
                "policy_loss": float(policy_loss.detach()),
                **representation_metrics,
                "total_loss": float(loss.detach()),
            }
        )
        return MethodResult(loss=loss, metrics=metrics, queried_indices=indices)


def _teacher_distance_variance(context, state, transition_variance):
    denominator = str(
        context.options.get("teacher_distance_denominator", "noise_scale_squared")
    ).lower()
    if denominator == "transition_variance":
        return transition_variance
    if denominator == "noise_scale_squared":
        extras = state.extras or {}
        variance = extras.get("noise_scale_squared")
        if variance is None:
            raise ValueError(
                "noise_scale_squared denominator requires stochastic trajectory metadata"
            )
        return variance
    raise ValueError(
        "teacher_distance_denominator must be transition_variance or noise_scale_squared"
    )


def _objective(context: MethodContext) -> str:
    explicit = context.options.get("objective")
    reward_mode = context.options.get("reward_mode")
    normalized_reward_mode = str(reward_mode).lower() if reward_mode is not None else None
    if normalized_reward_mode in {"task_only", "mixed"}:
        raise ValueError(
            "FlowOPD reward_mode task_only/mixed needs an external reward pipeline; "
            "this backend supports kl_only or gkd"
        )
    if explicit is not None:
        objective = str(explicit).lower()
        if normalized_reward_mode == "gkd" and objective != "gkd":
            raise ValueError(
                "FlowOPD objective and reward_mode disagree: "
                f"objective={objective}, reward_mode=gkd"
            )
        if normalized_reward_mode == "kl_only" and objective != "ppo":
            raise ValueError(
                "FlowOPD objective and reward_mode disagree: "
                f"objective={objective}, reward_mode=kl_only"
            )
    else:
        reward_mode = normalized_reward_mode or "kl_only"
        if reward_mode == "kl_only":
            objective = "ppo"
        elif reward_mode == "gkd":
            objective = "gkd"
        else:
            raise ValueError(f"Unsupported FlowOPD reward_mode: {reward_mode}")
    return objective


def _direct_velocity_loss(state, student, teacher):
    """Flow-OPD paper Eq. (15), the direct time-weighted velocity objective."""

    extras = state.extras or {}
    sigma = extras.get("sigma")
    noise_scale_squared = extras.get("noise_scale_squared")
    if sigma is None or noise_scale_squared is None:
        raise ValueError(
            "FlowOPD direct objective requires sigma and noise_scale_squared metadata"
        )
    sigma = torch.as_tensor(sigma, device=student.velocity.device, dtype=torch.float32)
    noise_scale_squared = torch.as_tensor(
        noise_scale_squared,
        device=student.velocity.device,
        dtype=torch.float32,
    ).clamp_min(1.0e-8)
    sigma = sigma.clamp_min(1.0e-8)
    diffusion_scale = noise_scale_squared.sqrt()
    # Eq. (15) uses the positive step length ``Delta t``.  The rollout stores
    # the reverse-time increment as ``delta_t = sigma_next - sigma < 0``.
    # Keep the paper's 1/2 factor; squaring delta_t here would implement a
    # different objective and makes the loss scale depend on the step size.
    step_size = -float(state.delta_t)
    if step_size <= 0.0:
        raise ValueError("FlowOPD direct objective requires delta_t < 0")
    weight = 0.5 * step_size * (
        diffusion_scale * (1.0 - sigma) / (2.0 * sigma) + 1.0 / diffusion_scale
    ).square()
    squared = (
        student.velocity.float() - teacher.velocity.detach().float()
    ).square()
    return (weight * squared).mean()
