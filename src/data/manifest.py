"""Deterministic dataset-manifest construction utilities."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load CSV or JSONL records without modifying the source dataset."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        with source.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix in {".jsonl", ".jsonlines"}:
        records: list[dict[str, Any]] = []
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected an object at {source}:{line_number}")
            records.append(value)
        return records
    raise ValueError(f"Unsupported manifest source format: {source}")


def deterministic_stratified_sample(
    records: Iterable[Mapping[str, Any]],
    *,
    total: int,
    seed: int,
    id_key: str,
    strata_keys: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Select a balanced, input-order-independent subset.

    Records are deduplicated strictly by ``id_key``. Within each stratum, the
    selection order is the SHA-256 rank of ``seed:id``. Round-robin selection
    balances strata and automatically redistributes quota when one is short.
    """
    if total <= 0:
        raise ValueError("total must be positive")

    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if id_key not in record or record[id_key] in (None, ""):
            raise ValueError(f"Every record must contain non-empty id key {id_key!r}")
        record_id = str(record[id_key])
        if record_id in by_id:
            raise ValueError(f"Duplicate record id {record_id!r}")
        by_id[record_id] = dict(record)
    if total > len(by_id):
        raise ValueError(f"Requested {total} records from only {len(by_id)} unique items")

    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in by_id.values():
        group = tuple(str(record.get(key, "")) for key in strata_keys)
        groups[group].append(record)

    def rank(record: Mapping[str, Any]) -> str:
        payload = f"{seed}:{record[id_key]}".encode()
        return hashlib.sha256(payload).hexdigest()

    ordered = {group: sorted(items, key=rank) for group, items in groups.items()}
    offsets = {group: 0 for group in ordered}
    selected: list[dict[str, Any]] = []
    group_order = sorted(ordered)
    while len(selected) < total:
        progressed = False
        for group in group_order:
            offset = offsets[group]
            if offset >= len(ordered[group]):
                continue
            selected.append(ordered[group][offset])
            offsets[group] += 1
            progressed = True
            if len(selected) == total:
                break
        if not progressed:
            raise RuntimeError("Unable to fill manifest quota")
    return selected


def deterministic_quota_sample(
    records: Iterable[Mapping[str, Any]],
    *,
    quotas: Mapping[str, int],
    seed: int,
    id_key: str,
    stratum_key: str,
    excluded_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Select exact, deterministic per-stratum quotas without replacement."""
    excluded = {str(value) for value in excluded_ids}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for source_record in records:
        record = dict(source_record)
        if id_key not in record or record[id_key] in (None, ""):
            raise ValueError(f"Every record must contain non-empty id key {id_key!r}")
        record_id = str(record[id_key])
        if record_id in seen:
            raise ValueError(f"Duplicate record id {record_id!r}")
        seen.add(record_id)
        if record_id in excluded:
            continue
        groups[str(record.get(stratum_key, ""))].append(record)

    selected: list[dict[str, Any]] = []
    for stratum, quota in quotas.items():
        if quota < 0:
            raise ValueError(f"Negative quota for {stratum}: {quota}")
        candidates = groups.get(str(stratum), [])
        if len(candidates) < quota:
            raise ValueError(f"Stratum {stratum!r} has {len(candidates)} records, requires {quota}")
        candidates.sort(
            key=lambda record: hashlib.sha256(
                f"{seed}:{stratum}:{record[id_key]}".encode()
            ).hexdigest()
        )
        selected.extend(candidates[:quota])
    return sorted(selected, key=lambda record: str(record[id_key]))


def deterministic_partition(
    records: Iterable[Mapping[str, Any]],
    *,
    split_sizes: Mapping[str, int],
    seed: int,
    id_key: str,
) -> dict[str, list[dict[str, Any]]]:
    """Create input-order-independent, disjoint fixed-size partitions."""
    items = [dict(record) for record in records]
    ordered = deterministic_stratified_sample(
        items,
        total=sum(split_sizes.values()),
        seed=seed,
        id_key=id_key,
    )
    partitions: dict[str, list[dict[str, Any]]] = {}
    offset = 0
    for split, size in split_sizes.items():
        partitions[split] = ordered[offset : offset + size]
        offset += size
    return partitions


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(records: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n")


def manifest_sha256(records: Iterable[Mapping[str, Any]]) -> str:
    """Hash records independent of JSON whitespace but sensitive to membership/order."""
    digest = hashlib.sha256()
    for record in records:
        payload = json.dumps(
            dict(record), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest.update(payload.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
