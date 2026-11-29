"""Frozen-artifact visual evaluation and statistical aggregation."""

from eval.aggregate import aggregate_scores, compare_systems
from eval.artifacts import load_generation_records, validate_generation_matrix

__all__ = [
    "aggregate_scores",
    "compare_systems",
    "load_generation_records",
    "validate_generation_matrix",
]
