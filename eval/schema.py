"""Schemas for generated-image artifacts and judge results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.data.schema import stable_hash

ARTIFACT_VERSION = 2
JUDGE_RESULT_VERSION = 1


def validate_generation(record: Mapping[str, Any]) -> None:
    required = (
        "artifact_version",
        "sample_id",
        "route",
        "system_id",
        "generation_seed",
        "image_path",
        "image_sha256",
        "manifest_sha256",
        "checkpoint_sha256",
        "config_sha256",
        "generation_code_sha256",
    )
    missing = [key for key in required if record.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Generation artifact missing fields: {missing}")
    if int(record["artifact_version"]) != ARTIFACT_VERSION:
        raise ValueError(f"Unsupported artifact_version: {record['artifact_version']}")


def judge_request_id(
    manifest_record: Mapping[str, Any], generation_record: Mapping[str, Any], backend_id: str
) -> str:
    return stable_hash(
        {
            "sample_id": manifest_record["sample_id"],
            "system_id": generation_record["system_id"],
            "generation_seed": generation_record["generation_seed"],
            "image_sha256": generation_record["image_sha256"],
            "judge": manifest_record.get("judge", {}),
            "backend_id": backend_id,
        }
    )


def validate_judge_result(record: Mapping[str, Any]) -> None:
    required = (
        "judge_result_version",
        "request_id",
        "sample_id",
        "system_id",
        "generation_seed",
        "backend",
        "model",
        "status",
    )
    missing = [key for key in required if record.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Judge result missing fields: {missing}")
    status = record["status"]
    scores = record.get("scores")
    overall = record.get("overall")
    if status == "not_applicable":
        if scores != {} or overall is not None:
            raise ValueError(
                "A not_applicable judge result must have empty scores and a null overall"
            )
        return
    if status != "ok":
        raise ValueError(f"Unsupported judge result status: {status!r}")
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("An ok judge result must have a non-empty scores mapping")
    for name, value in scores.items():
        if not 0 <= float(value) <= 10:
            raise ValueError(f"Judge score {name}={value} is outside [0, 10]")
    if overall is None or not 0 <= float(overall) <= 10:
        raise ValueError("Judge overall is outside [0, 10]")
