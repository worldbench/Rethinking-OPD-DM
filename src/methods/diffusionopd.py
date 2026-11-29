"""DiffusionOPD closed-form transition mean matching."""
from __future__ import annotations
from dataclasses import replace
from types import MappingProxyType
from src.losses import gaussian_mean_kl
from src.methods.base import DistillationMethod, MethodContext, MethodResult, add_representation_objective, dense_prefix_indices, representation_loss_for_pair
from src.sampling import fixed_progress_indices

class DiffusionOPDMethod(DistillationMethod):

    def loss_reduction(self, context: MethodContext) -> str:
        return _trajectory_reduction(context)

    def term_count(self, context: MethodContext) -> int:
        return len(_trajectory_indices(context))

    def compute_terms(self, context: MethodContext):
        indices = _trajectory_indices(context)
        for (index, state, student, teacher) in _query_predictions(context, indices):
            distill_loss = _diffusion_kl(context, state, student, teacher)
            representation_loss = representation_loss_for_pair(context, student, teacher)
            (loss, representation_metrics) = add_representation_objective(distill_loss, [representation_loss] if representation_loss is not None else [], context, reduction=self.loss_reduction(context))
            yield MethodResult(loss=loss, metrics=MappingProxyType({'distill_kl': float(distill_loss.detach()), 'query_count': float(len(indices)), 'teacher_forward_count': float(len(indices)), 'query_index': float(index), 'sparse_fixed_progress': float(_query_mode(context) in {'fixed_progress', 'route_fixed_progress', 'teacher_corrected_window'}), **representation_metrics, 'total_loss': float(loss.detach())}), queried_indices=(index,))

    def compute(self, context: MethodContext) -> MethodResult:
        indices = _trajectory_indices(context)
        losses = []
        representation_losses = []
        for (_, state, student, teacher) in _query_predictions(context, indices):
            losses.append(_diffusion_kl(context, state, student, teacher))
            representation_loss = representation_loss_for_pair(context, student, teacher)
            if representation_loss is not None:
                representation_losses.append(representation_loss)
        reduction = self.loss_reduction(context)
        distill_loss = sum(losses)
        if reduction == 'mean':
            distill_loss = distill_loss / len(losses)
        (loss, representation_metrics) = add_representation_objective(distill_loss, representation_losses, context, reduction=reduction)
        metrics = {'distill_kl': float((sum(losses) / len(losses)).detach()), 'query_count': float(len(indices)), 'teacher_forward_count': float(len(indices)), 'query_index': float(sum(indices) / len(indices)), 'sparse_fixed_progress': float(_query_mode(context) in {'fixed_progress', 'route_fixed_progress', 'teacher_corrected_window'}), **representation_metrics, 'total_loss': float(loss.detach())}
        return MethodResult(loss=loss, metrics=MappingProxyType(metrics), queried_indices=indices)

def _query_mode(context):
    return 'dense_prefix'

def _trajectory_indices(context):
    fraction = float(context.options.get('timestep_fraction', 0.99))
    return dense_prefix_indices(len(context.trajectory), fraction)

def _query_predictions(context, indices):
    for index in indices:
        state = context.trajectory[index]
        student = context.backend.student_field(state, context.sample)
        teacher = context.backend.teacher_field(context.route.teacher, state, context.sample)
        yield (index, state, student, teacher)

def _trajectory_reduction(context: MethodContext) -> str:
    mode = str(context.options.get('diffusion_weight_mode', 'transition')).lower()
    if mode in {'uniform', 'uniform_euler', 'official_dance'}:
        return 'sum'
    if mode in {'transition', 'paper', 'official_diffusion'}:
        return 'mean'
    raise ValueError('DiffusionOPD diffusion_weight_mode must be transition or uniform_euler')

def _diffusion_kl(context, state, student, teacher):
    """Return one DiffusionOPD per-state KL/squared-error term.

    The paper and DiffusionOPD use the transition mean.  DanceOPD's official
    Z-Image compatibility code writes the deterministic ODE surrogate as
    ``0.5 / N**2 * ||v_s-v_t||^2``; this is equivalent to the transition form
    on a uniform grid, but not on Z-Image's shifted (non-uniform) grid.  Keep
    both forms explicit so the reproduction overlay can select the upstream
    implementation without changing the default paper form.
    """
    mode = str(context.options.get('diffusion_weight_mode', 'transition')).lower()
    if mode in {'uniform', 'uniform_euler', 'official_dance'}:
        if student.transition_variance is not None:
            raise ValueError('diffusion_weight_mode=uniform_euler only applies to deterministic ODE')
        steps = max(1, len(context.trajectory))
        squared = (student.velocity.float() - teacher.velocity.detach().float()).square()
        return squared.mean() * (0.5 / float(steps ** 2))
    if mode not in {'transition', 'paper', 'official_diffusion'}:
        raise ValueError('DiffusionOPD diffusion_weight_mode must be transition or uniform_euler')
    denominator = str(context.options.get('teacher_distance_denominator', 'transition_variance')).lower()
    if denominator == 'transition_variance':
        variance = student.transition_variance
    elif denominator == 'noise_scale_squared':
        variance = (state.extras or {}).get('noise_scale_squared')
        if variance is None:
            raise ValueError('noise_scale_squared denominator requires stochastic trajectory metadata')
    else:
        raise ValueError('DiffusionOPD teacher_distance_denominator must be transition_variance or noise_scale_squared')
    return gaussian_mean_kl(student.transition_mean, teacher.transition_mean, variance)
