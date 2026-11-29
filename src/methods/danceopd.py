"""DanceOPD: sparse low-noise teacher queries with uniform velocity MSE."""
from __future__ import annotations
from types import MappingProxyType
import torch
from src.losses import velocity_mse
from src.methods.base import (
    DistillationMethod, MethodContext, MethodResult,
    add_representation_objective, representation_loss_for_pair,
)
from src.sampling import sample_query_indices

class DanceOPDMethod(DistillationMethod):
    def compute(self, context: MethodContext) -> MethodResult:
        query_count = int(context.route.query_k if context.route.query_k is not None
                          else context.options.get("k", 1))
        query_bias = str(context.route.query_bias or context.options.get("query_bias", "low_t"))
        indices = sample_query_indices(len(context.trajectory), query_count, query_bias)
        losses, representation_losses = [], []
        for index in indices:
            state = context.trajectory[index]
            student = context.backend.student_field(state, context.sample)
            teacher = context.backend.teacher_field(context.route.teacher, state, context.sample)
            losses.append(velocity_mse(student.velocity, teacher.velocity))
            representation_loss = representation_loss_for_pair(context, student, teacher)
            if representation_loss is not None:
                representation_losses.append(representation_loss)
        weights = torch.full_like(torch.stack([loss.detach().float() for loss in losses]), 1.0 / len(losses))
        velocity_loss = sum(weight * value for weight, value in zip(weights, losses, strict=True))
        loss, representation_metrics = add_representation_objective(velocity_loss, representation_losses, context)
        return MethodResult(loss=loss, metrics=MappingProxyType({
            "velocity_mse": float(velocity_loss.detach()), "query_count": float(len(indices)),
            "teacher_forward_count": float(len(indices)), "query_weight_min": float(weights.min()),
            "query_weight_max": float(weights.max()), **representation_metrics,
            "total_loss": float(loss.detach()),
        }), queried_indices=indices)
