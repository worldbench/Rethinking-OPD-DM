"""Deterministic route ledgers for full specialist releases.

The ledger is deliberately image-storage agnostic: it binds a stable raw locator,
model/prompt revisions and immutable input commitments to exactly one primary route.
Image bytes remain in their upstream tar or Parquet container.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SEED = 2026
I2I_ROUTES = ("I2I-LOCAL", "I2I-GLOBAL", "I2I-TEXT")
MI2I_ROUTES = ("MI2I-IDENTITY", "MI2I-COMPOSITION", "MI2I-SPATIAL")
TERMINAL_ROUTES = (*I2I_ROUTES, *MI2I_ROUTES, "EXCLUDE", "REVIEW")
LABEL_PRIORITY = {"internvl3_5_38b": 1, "uid": 2, "native": 3}
_SPATIAL_INSTRUCTION = re.compile(
    r"\b(?:pose|viewpoint|camera angle|front view|back view|side view|top view|"
    r"layout|relative position|positioned (?:to|on|above|below)|to the (?:left|right) of|"
    r"above|below|between|larger than|smaller than|same scale)\b",
    re.IGNORECASE,
)
_IDENTITY_TASK = re.compile(
    r"(?:human|person|persons|male character|female character|clothes)", re.IGNORECASE
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def stable_sample_id(
    source_dataset: str, source_revision: str, raw_locator: Mapping[str, Any]
) -> str:
    if not source_dataset or not source_revision or not raw_locator:
        raise ValueError("source dataset/revision/raw locator are required")
    return sha256_value([source_dataset, source_revision, dict(raw_locator)])


def stable_request_id(
    source_revision: str,
    sample_id: str,
    prompt_sha256: str,
    model_revision: str,
) -> str:
    values = (source_revision, sample_id, prompt_sha256, model_revision)
    if any(not value for value in values):
        raise ValueError("request-id inputs cannot be empty")
    return sha256_value(values)


def stable_shard(sample_id: str, num_shards: int) -> int:
    """Assign a stable sample ID to one deterministic disjoint worker shard."""
    if not sample_id or num_shards <= 0:
        raise ValueError("sample_id must be set and num_shards must be positive")
    return int(hashlib.sha256(sample_id.encode()).hexdigest(), 16) % num_shards


def route_mico(editing_type: str, instruction: str) -> tuple[str, tuple[str, ...]]:
    """Apply the preregistered MI2I priority to MICo task metadata and prompt."""
    if not editing_type.strip() or not instruction.strip():
        return "EXCLUDE", ("missing_mico_route_evidence",)
    if _SPATIAL_INSTRUCTION.search(instruction):
        return "MI2I-SPATIAL", ("explicit_spatial_instruction",)
    if _IDENTITY_TASK.search(editing_type):
        return "MI2I-IDENTITY", ("human_or_attribute_binding_task",)
    return "MI2I-COMPOSITION", ("object_scene_fusion_task",)


def route_omniref(reference_roles: Sequence[str], instruction: str) -> tuple[str, tuple[str, ...]]:
    """Route OmniRef from ordered role annotations under the same priority."""
    roles = tuple(str(role).strip().lower() for role in reference_roles if str(role).strip())
    if len(roles) < 2 or not instruction.strip():
        return "EXCLUDE", ("insufficient_omniref_evidence",)
    if "pose" in roles or _SPATIAL_INSTRUCTION.search(instruction):
        return "MI2I-SPATIAL", ("pose_or_spatial_reference",)
    if "subject" in roles:
        return "MI2I-IDENTITY", ("subject_identity_reference",)
    if set(roles).intersection({"style", "background", "lighting"}):
        return "MI2I-COMPOSITION", ("appearance_or_scene_reference",)
    return "EXCLUDE", ("unregistered_omniref_roles",)


@dataclass(frozen=True)
class RouteLedgerRow:
    schema_version: int
    sample_id: str
    source_dataset: str
    source_revision: str
    raw_locator: dict[str, Any]
    label_source: str
    native_label: str | None
    route: str
    confidence: float
    reason_codes: tuple[str, ...]
    model: str | None
    model_revision: str | None
    prompt_sha256: str
    input_commitments: tuple[str, ...]
    request_id: str
    raw_response_sha256: str | None
    attempt: int
    seed: int = SEED

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported route-ledger schema: {self.schema_version}")
        expected_sample_id = stable_sample_id(
            self.source_dataset, self.source_revision, self.raw_locator
        )
        if self.sample_id != expected_sample_id:
            raise ValueError(f"unstable sample_id for {self.source_dataset}: {self.sample_id}")
        if self.label_source not in LABEL_PRIORITY:
            raise ValueError(f"unsupported label source: {self.label_source}")
        if self.route not in TERMINAL_ROUTES:
            raise ValueError(f"unsupported specialist route: {self.route}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not self.reason_codes:
            raise ValueError("at least one reason code is required")
        if not self.input_commitments or any(not value for value in self.input_commitments):
            raise ValueError("input commitments cannot be empty")
        if self.seed != SEED or self.attempt <= 0:
            raise ValueError("seed must be 2026 and attempt must be positive")
        if self.label_source == "internvl3_5_38b":
            if not all((self.model, self.model_revision, self.raw_response_sha256)):
                raise ValueError("InternVL rows require model revision and raw response hash")
            expected_request = stable_request_id(
                self.source_revision,
                self.sample_id,
                self.prompt_sha256,
                str(self.model_revision),
            )
            if self.request_id != expected_request:
                raise ValueError("request_id does not match its immutable inputs")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        value = asdict(self)
        value["reason_codes"] = list(self.reason_codes)
        value["input_commitments"] = list(self.input_commitments)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RouteLedgerRow:
        row = cls(
            schema_version=int(value["schema_version"]),
            sample_id=str(value["sample_id"]),
            source_dataset=str(value["source_dataset"]),
            source_revision=str(value["source_revision"]),
            raw_locator=dict(value["raw_locator"]),
            label_source=str(value["label_source"]),
            native_label=(str(value["native_label"]) if value.get("native_label") else None),
            route=str(value["route"]),
            confidence=float(value["confidence"]),
            reason_codes=tuple(str(item) for item in value.get("reason_codes") or ()),
            model=(str(value["model"]) if value.get("model") else None),
            model_revision=(str(value["model_revision"]) if value.get("model_revision") else None),
            prompt_sha256=str(value["prompt_sha256"]),
            input_commitments=tuple(str(item) for item in value.get("input_commitments") or ()),
            request_id=str(value["request_id"]),
            raw_response_sha256=(
                str(value["raw_response_sha256"]) if value.get("raw_response_sha256") else None
            ),
            attempt=int(value["attempt"]),
            seed=int(value.get("seed", SEED)),
        )
        row.validate()
        return row


def parse_model_response(raw: str, *, input_mode: str) -> tuple[str, float, tuple[str, ...]]:
    """Parse one strict classifier response without treating invalid JSON as exclusion."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("route response is not valid JSON") from error
    if not isinstance(value, Mapping):
        raise TypeError("route response must be a JSON object")
    route = str(value.get("route", "")).upper()
    allowed = I2I_ROUTES if input_mode == "i2i" else MI2I_ROUTES if input_mode == "mi2i" else ()
    if route not in (*allowed, "EXCLUDE", "REVIEW"):
        raise ValueError(f"route {route!r} is invalid for {input_mode}")
    confidence = float(value.get("confidence", -1))
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be in [0, 1]")
    reasons = tuple(
        sorted({str(item).strip() for item in value.get("reason_codes") or () if str(item).strip()})
    )
    if not reasons:
        raise ValueError("reason_codes must be a non-empty list")
    return route, confidence, reasons


def merge_assignments(
    rows: Iterable[RouteLedgerRow],
) -> tuple[list[RouteLedgerRow], dict[str, int]]:
    """Resolve duplicates with the preregistered priority and conflict policy."""
    grouped: dict[str, list[RouteLedgerRow]] = {}
    for row in rows:
        row.validate()
        grouped.setdefault(row.sample_id, []).append(row)
    output: list[RouteLedgerRow] = []
    stats = Counter()
    for sample_id in sorted(grouped):
        candidates = grouped[sample_id]
        best_priority = max(LABEL_PRIORITY[row.label_source] for row in candidates)
        best = [row for row in candidates if LABEL_PRIORITY[row.label_source] == best_priority]
        routes = {row.route for row in best}
        if len(routes) == 1:
            winner = min(best, key=lambda row: canonical_json(row.to_dict()))
        else:
            template = min(best, key=lambda row: canonical_json(row.to_dict()))
            winner = RouteLedgerRow(
                **{
                    **template.__dict__,
                    "route": "EXCLUDE",
                    "confidence": 1.0,
                    "reason_codes": ("same_priority_route_conflict",),
                }
            )
            stats["same_priority_conflicts"] += 1
        stats[f"selected_{winner.label_source}"] += 1
        output.append(winner)
    return output, dict(sorted(stats.items()))


def deterministic_stratified_probe(
    rows: Sequence[Mapping[str, Any]],
    *,
    size: int,
    stratum_key: str,
    seed: int = SEED,
) -> list[Mapping[str, Any]]:
    if size <= 0 or size > len(rows):
        raise ValueError("probe size must be within the population")
    strata: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        strata.setdefault(str(row.get(stratum_key, "")), []).append(row)
    ordered_strata = sorted(strata)
    selected: list[Mapping[str, Any]] = []
    allocations: dict[str, int] = {}
    remaining = size
    remaining_population = len(rows)
    for index, name in enumerate(ordered_strata):
        population = len(strata[name])
        allocation = (
            remaining
            if index == len(ordered_strata) - 1
            else min(population, round(remaining * population / remaining_population))
        )
        allocations[name] = allocation
        remaining -= allocation
        remaining_population -= population
    for name in ordered_strata:
        ranked = sorted(
            strata[name],
            key=lambda row: sha256_value([seed, name, row.get("sample_id"), row]),
        )
        selected.extend(ranked[: allocations[name]])
    if len(selected) != size:
        raise RuntimeError(f"stratified probe selected {len(selected)} rows, expected {size}")
    return sorted(selected, key=lambda row: str(row.get("sample_id", "")))


def write_ledger(path: str | Path, rows: Iterable[RouteLedgerRow]) -> str:
    path = Path(path)
    normalized = sorted((row.to_dict() for row in rows), key=lambda row: row["sample_id"])
    if len({row["sample_id"] for row in normalized}) != len(normalized):
        raise ValueError("final route ledger contains duplicate sample IDs")
    payload = "".join(canonical_json(row) + "\n" for row in normalized)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(payload, encoding="utf-8")
    partial.replace(path)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_ledger(path: str | Path) -> list[RouteLedgerRow]:
    rows = []
    ledger_path = Path(path)
    with ledger_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid route-ledger JSONL at {ledger_path}:{line_number}"
                ) from error
            rows.append(RouteLedgerRow.from_dict(value))
    if len({row.sample_id for row in rows}) != len(rows):
        raise ValueError("route ledger contains duplicate sample IDs")
    return rows
