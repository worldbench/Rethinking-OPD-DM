"""Generation artifact loading, hashing, and completeness gates."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.schema import validate_generation
from src.data.manifest import file_sha256, load_records


def load_generation_records(path: str | Path) -> list[dict[str, Any]]:
    records = load_records(path)
    for record in records:
        validate_generation(record)
    return records


def validate_generation_matrix(
    manifest: Iterable[Mapping[str, Any]],
    generations: Iterable[Mapping[str, Any]],
    *,
    systems: Sequence[str] | None = None,
    verify_images: bool = False,
) -> dict[str, Any]:
    manifest_items = [dict(record) for record in manifest]
    generated = [dict(record) for record in generations]
    manifest_by_id = {str(record["sample_id"]): record for record in manifest_items}
    expected_systems = tuple(systems or sorted({str(item["system_id"]) for item in generated}))
    expected = {
        (sample_id, system, int(seed))
        for sample_id, record in manifest_by_id.items()
        for system in expected_systems
        for seed in record.get("generation_seeds", ())
    }
    observed: dict[tuple[str, str, int], dict[str, Any]] = {}
    errors: list[str] = []
    for record in generated:
        validate_generation(record)
        key = (
            str(record["sample_id"]),
            str(record["system_id"]),
            int(record["generation_seed"]),
        )
        if key in observed:
            errors.append(f"duplicate generation: {key}")
        observed[key] = record
        manifest_record = manifest_by_id.get(key[0])
        if manifest_record is None:
            errors.append(f"unknown sample: {key[0]}")
        elif record["route"] != manifest_record["route"]:
            errors.append(f"route mismatch: {key}")
        if verify_images:
            image = Path(str(record["image_path"]))
            if not image.is_file():
                errors.append(f"missing image: {image}")
            elif file_sha256(image) != record["image_sha256"]:
                errors.append(f"image hash mismatch: {image}")
    missing = sorted(expected - set(observed))
    unexpected = sorted(set(observed) - expected)
    return {
        "status": "pass" if not errors and not missing and not unexpected else "fail",
        "expected": len(expected),
        "observed": len(observed),
        "missing": [list(value) for value in missing[:100]],
        "unexpected": [list(value) for value in unexpected[:100]],
        "errors": errors[:100],
        "counts_by_system": dict(sorted(Counter(key[1] for key in observed).items())),
    }


def write_generation_record(record: Mapping[str, Any], path: str | Path) -> None:
    validate_generation(record)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n")


def index_generation_inputs(
    manifest_path: str | Path,
    inputs: Iterable[Mapping[str, Any]],
    output: str | Path,
    *,
    checkpoint_hashes: Mapping[str, str],
    config_hashes: Mapping[str, str],
    code_hashes: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Turn a generator's image map into hash-verified immutable artifacts."""
    manifest = load_records(manifest_path)
    manifest_by_id = {str(record["sample_id"]): record for record in manifest}
    manifest_hash = file_sha256(manifest_path)
    indexed: list[dict[str, Any]] = []
    for source in inputs:
        sample_id = str(source["sample_id"])
        system_id = str(source["system_id"])
        seed = int(source["generation_seed"])
        sample = manifest_by_id.get(sample_id)
        if sample is None:
            raise ValueError(f"Unknown manifest sample: {sample_id}")
        if seed not in sample.get("generation_seeds", ()):
            raise ValueError(f"Unexpected generation seed {seed} for {sample_id}")
        image = Path(str(source["image_path"])).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        checkpoint_sha = source.get("checkpoint_sha256") or checkpoint_hashes.get(system_id)
        config_sha = source.get("config_sha256") or config_hashes.get(system_id)
        code_sha = source.get("generation_code_sha256") or (code_hashes or {}).get(system_id)
        if not checkpoint_sha or not config_sha or not code_sha:
            raise ValueError(
                f"Missing checkpoint/config/generation-code hash for system {system_id}"
            )
        record = {
            "artifact_version": 2,
            "sample_id": sample_id,
            "route": sample["route"],
            "system_id": system_id,
            "generation_seed": seed,
            "image_path": str(image),
            "image_sha256": file_sha256(image),
            "manifest_sha256": manifest_hash,
            "checkpoint_sha256": str(checkpoint_sha),
            "config_sha256": str(config_sha),
            "generation_code_sha256": str(code_sha),
        }
        for key in ("source_checkpoint_route", "cross_route_checkpoint"):
            if key in source:
                record[key] = source[key]
        validate_generation(record)
        indexed.append(record)
    keys = [
        (record["sample_id"], record["system_id"], record["generation_seed"]) for record in indexed
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate sample/system/seed generation input")
    indexed.sort(
        key=lambda record: (record["sample_id"], record["system_id"], record["generation_seed"])
    )
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Refusing to replace artifact index: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in indexed:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return indexed
