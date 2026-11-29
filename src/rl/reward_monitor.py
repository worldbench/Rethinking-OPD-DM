"""Fixed-condition expected-reward plateau decisions, independent of training scores."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MonitorSettings:
    enabled: bool = False
    count: int = 12
    every_updates: int = 1
    patience: int = 3
    minimum_updates: int = 1
    min_delta: float = 0.01
    seed: int = 2026
    require_nondecreasing: bool = False
    minimum_expected_by_update: tuple[float, ...] = ()

    @classmethod
    def from_raw(cls, raw: dict | None) -> MonitorSettings:
        values = dict(raw or {})
        thresholds = values.get("minimum_expected_by_update", ())
        if not isinstance(thresholds, (list, tuple)):
            raise TypeError("reward monitor update thresholds must be a list")
        values["minimum_expected_by_update"] = tuple(float(value) for value in thresholds)
        settings = cls(**values)
        if not isinstance(settings.enabled, bool):
            raise TypeError("reward monitor enabled must be boolean")
        if not isinstance(settings.require_nondecreasing, bool):
            raise TypeError("reward monitor require_nondecreasing must be boolean")
        for key in ("count", "every_updates", "patience", "minimum_updates", "seed"):
            value = getattr(settings, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"reward monitor {key} must be a positive integer")
        if not math.isfinite(settings.min_delta) or settings.min_delta <= 0:
            raise ValueError("reward monitor min_delta must be finite and positive")
        if any(
            not math.isfinite(value) or not 1 <= value <= 5
            for value in settings.minimum_expected_by_update
        ):
            raise ValueError("reward monitor update thresholds must lie on the 1–5 scale")
        return settings


def advance_monitor(state: dict | None, observation: dict, settings: MonitorSettings) -> dict:
    """A baseline plus patience consecutive sub-threshold checkpoint improvements.

    All decisions use the mean *expected* rating on the same ordered conditions
    and noise seeds, including when the training arm uses integer rewards.
    Monitoring is an adaptive stopping diagnostic, not a significance test.
    """
    previous = state or {}
    update = observation["update"]
    cases = observation["cases"]
    if not settings.enabled or len(cases) != settings.count:
        raise ValueError("reward monitor is disabled or has the wrong case count")
    if not isinstance(update, int) or isinstance(update, bool) or update < 0:
        raise ValueError("monitor update must be a nonnegative integer")
    if not previous and update != 0:
        raise ValueError("reward monitor requires an update-zero baseline")
    if previous and (previous["early_stopped"] or update <= previous["last_update"]):
        raise ValueError("monitor observation is stopped, duplicate, or out of order")
    identities = []
    for case in cases:
        if case["seed"] != settings.seed:
            raise ValueError("monitor noise seed changed")
        identities.append((case["condition_id"], case["seed"], case["condition_sha256"]))
        if not math.isfinite(case["expected_score"]) or not 1 <= case["expected_score"] <= 5:
            raise ValueError("monitor expected reward must be finite on the 1–5 scale")
        if case["discrete_score"] not in (1, 2, 3, 4, 5):
            raise ValueError("monitor discrete reward must be a 1–5 integer")
    if len({item[0] for item in identities}) != len(identities):
        raise ValueError("monitor conditions must be distinct")
    if previous and identities != [tuple(item) for item in previous["identities"]]:
        raise ValueError("monitor fixed condition/source/reference identity changed")
    mean = math.fsum(case["expected_score"] for case in cases) / len(cases)
    required = (
        settings.minimum_expected_by_update[update - 1]
        if 0 < update <= len(settings.minimum_expected_by_update)
        else None
    )
    threshold_passed = required is None or mean > required
    baseline = previous.get("baseline_mean", mean)
    best = previous.get("best_mean", mean)
    improvement = bool(previous) and mean - best >= settings.min_delta - 1e-12
    regression = bool(previous) and mean < previous["last_mean"] - 1e-12
    bad = 0 if not previous or improvement else previous["consecutive_nonimprovements"] + 1
    stopped = update >= settings.minimum_updates and bad >= settings.patience
    record = copy.deepcopy(observation)
    record.update({
        "expected_mean": mean,
        "discrete_mean": math.fsum(case["discrete_score"] for case in cases) / len(cases),
        "delta_from_baseline": mean - baseline,
        "delta_from_previous": mean - previous.get("last_mean", mean),
        "regression_detected": regression,
        "improved": improvement,
        "consecutive_nonimprovements": bad,
        "early_stopped": stopped or not threshold_passed,
        "minimum_required_expected_mean": required,
        "threshold_passed": threshold_passed,
    })
    return {
        **asdict(settings), "identities": identities, "baseline_mean": baseline,
        "best_mean": mean if improvement or not previous else best,
        "best_update": update if improvement or not previous else previous["best_update"],
        "last_mean": mean, "last_update": update, "consecutive_nonimprovements": bad,
        "observations": previous.get("observations", 0) + 1,
        "monitor_requests": previous.get("monitor_requests", 0) + len(cases),
        "early_stopped": stopped or not threshold_passed,
        "regression_detected": regression,
        "stop_reason": (
            "minimum_expected_reward_not_met"
            if not threshold_passed
            else "fixed_expected_reward_plateau"
            if stopped
            else None
        ),
        "last_observation": record,
        "baseline_image_sha256": previous.get(
            "baseline_image_sha256", [case["image_sha256"] for case in cases]
        ),
    }
