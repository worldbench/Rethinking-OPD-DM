"""Prompt and task-route records."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class PromptRecord:
    prompt: str
    route: str | None = None
    # Formal training keeps images in their original tar/Parquet containers.
    # Backends therefore also accept the zero-copy image locators returned by
    # ``src.teacher.data`` instead of coercing every value to a path string.
    source_image: Any | None = None
    reference_images: tuple[Any, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}), repr=False)

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("Prompt cannot be empty")


def records_from_config(data_config: Mapping[str, Any]) -> tuple[PromptRecord, ...]:
    default_route = data_config.get("default_route")
    inline = data_config.get("records") or ()
    if inline:
        records = tuple(_record_from_mapping(item, default_route) for item in inline)
    else:
        records = _load_prompt_file(data_config, default_route)
    max_records = data_config.get("max_records")
    if max_records is None:
        return records
    limit = int(max_records)
    if limit <= 0:
        raise ValueError("data.max_records must be positive")
    return records[:limit]


def _load_prompt_file(
    data_config: Mapping[str, Any], default_route: str | None
) -> tuple[PromptRecord, ...]:
    configured_path = data_config.get("file") or data_config.get("csv")
    if not configured_path:
        raise ValueError("data.records, data.file, or data.csv is required")
    path = Path(str(configured_path))
    configured_format = data_config.get("format")
    file_format = str(configured_format or path.suffix.lstrip(".")).lower()
    prompt_column = str(data_config.get("prompt_column", "prompt"))
    route_column = str(data_config.get("route_column", "route"))
    if file_format == "csv":
        return _load_csv(path, prompt_column, route_column, default_route)
    if file_format in {"txt", "text"}:
        return _load_text(path, default_route)
    if file_format in {"jsonl", "jsonlines"}:
        return _load_jsonl(path, prompt_column, route_column, default_route)
    raise ValueError(f"Unsupported prompt file format {file_format!r}: {path}")


def _record_from_mapping(item: Mapping[str, Any], default_route: str | None = None) -> PromptRecord:
    refs = item.get("reference_images") or ()
    if isinstance(refs, str):
        try:
            decoded = json.loads(refs)
            refs = decoded if isinstance(decoded, list) else [refs]
        except json.JSONDecodeError:
            refs = [part.strip() for part in refs.split("|") if part.strip()]
    known = {"prompt", "route", "source_image", "reference_images"}
    metadata = MappingProxyType({key: value for key, value in item.items() if key not in known})
    return PromptRecord(
        prompt=str(item.get("prompt", "")),
        route=(
            str(item["route"])
            if item.get("route") not in (None, "")
            else str(default_route)
            if default_route not in (None, "")
            else None
        ),
        source_image=(
            str(item["source_image"]) if item.get("source_image") not in (None, "") else None
        ),
        reference_images=tuple(str(value) for value in refs),
        metadata=metadata,
    )


def _load_csv(
    path: Path,
    prompt_column: str,
    route_column: str,
    default_route: str | None,
) -> tuple[PromptRecord, ...]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = tuple(csv.DictReader(handle))
    records = tuple(
        _record_from_mapping(
            {**row, "prompt": row.get(prompt_column, ""), "route": row.get(route_column)},
            default_route,
        )
        for row in rows
    )
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def _load_text(path: Path, default_route: str | None) -> tuple[PromptRecord, ...]:
    prompts = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    records = tuple(
        PromptRecord(prompt=prompt, route=default_route) for prompt in prompts if prompt
    )
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def _load_jsonl(
    path: Path,
    prompt_column: str,
    route_column: str,
    default_route: str | None,
) -> tuple[PromptRecord, ...]:
    lines = tuple(
        (line_number, line)
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if line.strip()
    )
    records = tuple(
        _jsonl_record(path, line_number, line, prompt_column, route_column, default_route)
        for line_number, line in lines
    )
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def _jsonl_record(
    path: Path,
    line_number: int,
    line: str,
    prompt_column: str,
    route_column: str,
    default_route: str | None,
) -> PromptRecord:
    try:
        decoded = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    if not isinstance(decoded, Mapping):
        raise TypeError(f"JSONL record must be an object at {path}:{line_number}")
    item = {
        **decoded,
        "prompt": decoded.get(prompt_column, ""),
        "route": decoded.get(route_column),
    }
    return _record_from_mapping(item, default_route)
