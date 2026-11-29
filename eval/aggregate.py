"""Seed-aware macro aggregation, stratified bootstrap CIs, and paired comparisons."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import mean
from typing import Any

from eval.schema import validate_judge_result


def _sample_level(results: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for result in results:
        validate_judge_result(result)
        if result["status"] != "ok":
            continue
        key = (
            str(result["system_id"]),
            str(result["route"]),
            str(result["subtask"]),
            str(result["sample_id"]),
        )
        groups[key].append(float(result["overall"]))
    return [
        {
            "system_id": key[0],
            "route": key[1],
            "subtask": key[2],
            "sample_id": key[3],
            "score": mean(values),
            "generation_count": len(values),
        }
        for key, values in groups.items()
    ]


def aggregate_scores(
    results: Iterable[Mapping[str, Any]],
    *,
    bootstrap_seed: int = 2026,
    bootstrap_samples: int = 10000,
) -> dict[str, Any]:
    result_items = [dict(result) for result in results]
    for result in result_items:
        validate_judge_result(result)
    status_counts = {
        "n_total": len(result_items),
        "n_ok": sum(result["status"] == "ok" for result in result_items),
        "n_not_applicable": sum(
            result["status"] == "not_applicable" for result in result_items
        ),
    }
    samples = _sample_level(result_items)
    slices: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for item in samples:
        slices[(item["system_id"], item["route"], item["subtask"])].append(item["score"])
    slice_rows = [
        {
            "system_id": key[0],
            "route": key[1],
            "subtask": key[2],
            "mean": mean(values),
            "n": len(values),
        }
        for key, values in sorted(slices.items())
    ]
    route_groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(dict)
    for (system, route, subtask), values in slices.items():
        route_groups[(system, route)][subtask] = values
    route_rows: list[dict[str, Any]] = []
    for index, (key, strata) in enumerate(sorted(route_groups.items())):
        point = mean(mean(values) for values in strata.values())
        draws = _stratified_draws(
            strata,
            seed=bootstrap_seed + index,
            count=bootstrap_samples,
        )
        route_rows.append(
            {
                "system_id": key[0],
                "route": key[1],
                "macro_mean": point,
                "ci95": [_quantile(draws, 0.025), _quantile(draws, 0.975)],
                "samples": sum(len(values) for values in strata.values()),
                "subtasks": len(strata),
            }
        )
    criterion_groups: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for result in result_items:
        if result["status"] != "ok":
            continue
        prefix = (
            str(result["system_id"]),
            str(result["route"]),
            str(result["subtask"]),
        )
        for criterion, value in result["scores"].items():
            criterion_groups[(*prefix, str(criterion))].append(float(value))
    criterion_rows = [
        {
            "system_id": key[0],
            "route": key[1],
            "subtask": key[2],
            "criterion": key[3],
            "mean": mean(values),
            "n": len(values),
        }
        for key, values in sorted(criterion_groups.items())
    ]
    system_routes: dict[str, list[float]] = defaultdict(list)
    for row in route_rows:
        system_routes[row["system_id"]].append(float(row["macro_mean"]))
    system_rows = [
        {
            "system_id": system,
            "route_macro_mean": mean(values),
            "routes": len(values),
        }
        for system, values in sorted(system_routes.items())
    ]
    return {
        "aggregate_schema_version": 2,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_samples": bootstrap_samples,
        "seed_protocol": "one fixed generation per sample (seed=2026)",
        **status_counts,
        "slice_rows": slice_rows,
        "route_rows": route_rows,
        "criterion_rows": criterion_rows,
        "system_rows": system_rows,
    }


def compare_systems(
    results: Iterable[Mapping[str, Any]],
    left: str,
    right: str,
    *,
    bootstrap_seed: int = 2026,
    bootstrap_samples: int = 10000,
) -> list[dict[str, Any]]:
    samples = _sample_level(results)
    lookup = {
        (item["system_id"], item["route"], item["subtask"], item["sample_id"]): item["score"]
        for item in samples
    }
    strata_by_route: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (system, route, subtask, sample_id), left_score in lookup.items():
        if system != left:
            continue
        right_key = (right, route, subtask, sample_id)
        if right_key in lookup:
            strata_by_route[route][subtask].append(left_score - lookup[right_key])
    rows: list[dict[str, Any]] = []
    for index, (route, strata) in enumerate(sorted(strata_by_route.items())):
        point = mean(mean(values) for values in strata.values())
        draws = _stratified_draws(strata, seed=bootstrap_seed + index, count=bootstrap_samples)
        rows.append(
            {
                "route": route,
                "left": left,
                "right": right,
                "macro_delta": point,
                "ci95": [_quantile(draws, 0.025), _quantile(draws, 0.975)],
                "p_two_sided": 2
                * min(
                    sum(value <= 0 for value in draws) / len(draws),
                    sum(value >= 0 for value in draws) / len(draws),
                ),
                "paired_samples": sum(len(values) for values in strata.values()),
            }
        )
    return rows


def _stratified_draws(strata: Mapping[str, list[float]], *, seed: int, count: int) -> list[float]:
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(count):
        stratum_means = []
        for values in strata.values():
            sampled = [values[rng.randrange(len(values))] for _ in values]
            stratum_means.append(mean(sampled))
        draws.append(mean(stratum_means))
    return sorted(draws)


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("Cannot compute quantile of empty values")
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight
