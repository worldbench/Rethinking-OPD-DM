"""Train-only, frozen reward normalization for E5."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class RewardNormalization:
    component: str
    model: str
    model_revision: str
    route: str
    split: str
    sample_count: int
    mean: float
    std: float
    source_manifest: str
    source_manifest_sha256: str
    selected_ids_sha256: str

    def __post_init__(self) -> None:
        if self.split != "train":
            raise ValueError("reward normalization must use the train split, never test data")
        if self.sample_count <= 1:
            raise ValueError("reward normalization requires at least two train samples")
        if not math.isfinite(self.mean) or not math.isfinite(self.std) or self.std <= 0:
            raise ValueError("reward normalization mean/std must be finite and std positive")
        for label, digest in (
            ("source_manifest_sha256", self.source_manifest_sha256),
            ("selected_ids_sha256", self.selected_ids_sha256),
        ):
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError(f"{label} must be a lowercase SHA-256 digest")

    def standardize(self, value: float) -> float:
        result = (float(value) - self.mean) / self.std
        if not math.isfinite(result):
            raise ValueError("standardized reward is not finite")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"version": 1, **self.__dict__}

    @classmethod
    def from_file(cls, path: str | Path) -> RewardNormalization:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if int(raw.pop("version", -1)) != 1:
            raise ValueError("unsupported reward normalization version")
        return cls(**raw)


def fit_reward_normalization(
    rows: Iterable[Mapping[str, Any]],
    *,
    component: str,
    model: str,
    model_revision: str,
    route: str,
    source_manifest: str,
    source_manifest_sha256: str,
    expected_sample_count: int | None = None,
) -> RewardNormalization:
    selected: list[tuple[str, float]] = []
    for row in rows:
        if str(row.get("split", "")).lower() != "train":
            raise ValueError("normalization input contains a non-train sample")
        if str(row.get("route", "")).upper() != route.upper():
            raise ValueError("normalization input route differs from its contract")
        if str(row.get("component", "")) != component:
            raise ValueError("normalization input component differs from its contract")
        if (
            str(row.get("source_manifest", "")) != source_manifest
            or str(row.get("source_manifest_sha256", "")) != source_manifest_sha256
        ):
            raise ValueError("normalization input is not bound to its declared train manifest")
        sample_id = str(row.get("sample_id", ""))
        if not sample_id:
            raise ValueError("normalization row requires sample_id")
        value = float(row["raw_score"])
        if not math.isfinite(value):
            raise ValueError("normalization raw score must be finite")
        selected.append((sample_id, value))
    ids = [item[0] for item in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("normalization sample IDs must be unique")
    if len(ids) <= 1:
        raise ValueError("normalization requires at least two rows")
    if expected_sample_count is not None and len(ids) != int(expected_sample_count):
        raise ValueError(
            f"normalization requires exactly {int(expected_sample_count)} rows, got {len(ids)}"
        )
    values = [item[1] for item in selected]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    if std <= 0:
        raise ValueError("normalization scores have zero variance")
    return RewardNormalization(
        component=component,
        model=model,
        model_revision=model_revision,
        route=route.upper(),
        split="train",
        sample_count=len(values),
        mean=mean,
        std=std,
        source_manifest=source_manifest,
        source_manifest_sha256=source_manifest_sha256,
        selected_ids_sha256=_canonical_sha256(ids),
    )


def combine_standardized(
    raw_scores: Mapping[str, float],
    normalizations: Mapping[str, RewardNormalization],
) -> tuple[float, dict[str, float]]:
    """Equal-weight the exact standardized components declared by the run."""

    if not raw_scores or set(raw_scores) != set(normalizations):
        raise ValueError("raw reward components and normalization components must match exactly")
    standardized = {
        name: normalizations[name].standardize(value) for name, value in raw_scores.items()
    }
    return sum(standardized.values()) / len(standardized), standardized
