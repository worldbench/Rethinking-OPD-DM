"""Canonical, versioned records shared by every paper dataset route."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

SCHEMA_VERSION = 1

ROUTE_INPUT_MODE = {
    "T2I-GENERAL": "t2i",
    "T2I-TEXT": "t2i",
    "T2I-PORTRAIT": "t2i",
    "T2I-DESIGN": "t2i",
    "T2I-REALISM": "t2i",
    "I2I-LOCAL": "i2i",
    "I2I-GLOBAL": "i2i",
    "I2I-TEXT": "i2i",
    "I2I-HELDOUT": "i2i",
    "MI2I-IDENTITY": "mi2i",
    "MI2I-COMPOSITION": "mi2i",
    "MI2I-SPATIAL": "mi2i",
    "MI2I-HELDOUT": "mi2i",
}

TRAINABLE_ROUTES = tuple(route for route in ROUTE_INPUT_MODE if "HELDOUT" not in route)
HELDOUT_ROUTES = tuple(route for route in ROUTE_INPUT_MODE if "HELDOUT" in route)


def normalize_text(value: Any) -> str:
    """Normalize text for leakage detection, never for user-visible prompts."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_record(
    *,
    sample_id: str,
    route: str,
    split: str,
    prompt: str,
    subtask: str,
    dataset: str,
    dataset_revision: str,
    source_image: str | None = None,
    reference_images: Iterable[str] = (),
    reference_roles: Iterable[str] = (),
    target_image: str | None = None,
    attributes: Iterable[str] = (),
    preservation: Iterable[str] = (),
    edit_scope: str = "none",
    judge: Mapping[str, Any] | None = None,
    generation_seeds: Iterable[int] = (),
    source_identity: str | None = None,
    reference_identities: Iterable[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create and validate a JSON-serializable manifest record."""
    record = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": str(sample_id),
        "route": route,
        "input_mode": ROUTE_INPUT_MODE.get(route, ""),
        "split": split,
        "prompt": str(prompt),
        "prompt_fingerprint": stable_hash(normalize_text(prompt)),
        "subtask": str(subtask),
        "attributes": sorted({str(value) for value in attributes if str(value)}),
        "preservation": sorted({str(value) for value in preservation if str(value)}),
        "edit_scope": edit_scope,
        "source_image": source_image,
        "reference_images": [str(value) for value in reference_images],
        "reference_roles": [str(value) for value in reference_roles],
        "target_image": target_image,
        "source_identity": source_identity,
        "reference_identities": [str(value) for value in reference_identities],
        "dataset": dataset,
        "dataset_revision": dataset_revision,
        "judge": dict(judge or {}),
        "generation_seeds": [int(value) for value in generation_seeds],
        "metadata": dict(metadata or {}),
    }
    validate_record(record)
    return record


def validate_record(record: Mapping[str, Any]) -> None:
    required = (
        "schema_version",
        "sample_id",
        "route",
        "input_mode",
        "split",
        "prompt",
        "subtask",
        "dataset",
        "dataset_revision",
    )
    missing = [key for key in required if record.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Manifest record is missing fields: {', '.join(missing)}")
    if int(record["schema_version"]) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {record['schema_version']}")
    route = str(record["route"])
    if route not in ROUTE_INPUT_MODE:
        raise ValueError(f"Unknown task route: {route}")
    mode = ROUTE_INPUT_MODE[route]
    if record["input_mode"] != mode:
        raise ValueError(f"Route {route} requires input_mode={mode}")
    if not str(record["prompt"]).strip():
        raise ValueError("prompt cannot be empty")
    source = record.get("source_image")
    references = list(record.get("reference_images") or ())
    roles = list(record.get("reference_roles") or ())
    if mode == "t2i" and (source or references):
        raise ValueError(f"T2I record {record['sample_id']} cannot contain source/reference images")
    if mode == "i2i" and not source:
        raise ValueError(f"I2I record {record['sample_id']} requires source_image")
    if mode == "mi2i" and len(references) < 2:
        raise ValueError(f"MI2I record {record['sample_id']} requires at least two references")
    if roles and len(roles) != len(references):
        raise ValueError("reference_roles must be empty or match reference_images length")
    seeds = list(record.get("generation_seeds") or ())
    if len(seeds) != len(set(seeds)):
        raise ValueError("generation_seeds must be unique")


def validate_records(records: Iterable[Mapping[str, Any]]) -> None:
    seen: set[str] = set()
    for record in records:
        validate_record(record)
        sample_id = str(record["sample_id"])
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        seen.add(sample_id)
