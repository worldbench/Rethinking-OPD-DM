"""Consume reusable fixed-size route packages in formal OPD runs."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from src.data import PromptRecord

FORMAL_POPULATION_ROWS = 100_000
FORMAL_SUBSET_ROWS = 3_000


@dataclass(frozen=True)
class FixedPrefixSpec:
    population_size_per_route: int
    subset_start_per_route: int
    subset_size_per_route: int
    expected_world_size: int
    seed: int

    @classmethod
    def from_config(cls, value: Mapping[str, Any]) -> FixedPrefixSpec:
        spec = cls(
            population_size_per_route=int(value.get("population_size_per_route", 0)),
            subset_start_per_route=int(value.get("subset_start_per_route", -1)),
            subset_size_per_route=int(value.get("subset_size_per_route", 0)),
            expected_world_size=int(value.get("expected_world_size", 0)),
            seed=int(value.get("seed", 0)),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.seed != 2026:
            raise ValueError("Formal prefix selection is fixed to seed=2026")
        if self.population_size_per_route not in {FORMAL_POPULATION_ROWS, FORMAL_SUBSET_ROWS}:
            raise ValueError("Formal prefix population must be exactly 100,000 rows per route")
        if self.subset_start_per_route != 0:
            raise ValueError("Formal subset must start at row zero of the training order")
        if self.subset_size_per_route != FORMAL_SUBSET_ROWS:
            raise ValueError("Formal prefix must contain exactly 3,000 rows per route")
        if self.expected_world_size <= 0:
            raise ValueError("expected_world_size must be positive")
        if self.population_size_per_route % self.expected_world_size:
            raise ValueError("Formal population must divide expected_world_size exactly")
        if self.subset_size_per_route % self.expected_world_size:
            raise ValueError("Formal subset must divide expected_world_size exactly")

    @property
    def local_subset_size(self) -> int:
        return self.subset_size_per_route // self.expected_world_size

    def global_position(self, *, rank: int, local_position: int) -> int:
        if not 0 <= rank < self.expected_world_size:
            raise ValueError("rank is outside expected_world_size")
        if not 0 <= local_position < self.local_subset_size:
            raise ValueError("local_position is outside the fixed local subset")
        return local_position * self.expected_world_size + rank


@dataclass(frozen=True)
class FormalRouteStream:
    route: str
    dataset_dir: str
    release_id: str
    release_rows: int
    release_manifest_sha256: str
    local_size: int
    records: Iterator[PromptRecord]

    def contract(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "dataset_dir": self.dataset_dir,
            "release_id": self.release_id,
            "release_rows": self.release_rows,
            "release_manifest_sha256": self.release_manifest_sha256,
            "local_size_per_rank": self.local_size,
        }


def validate_formal_prefix_config(
    data_config: Mapping[str, Any], *, routing_names: Sequence[str]
) -> FixedPrefixSpec:
    raw = data_config.get("formal_prefix")
    if not isinstance(raw, Mapping):
        raise TypeError("data.formal_prefix must be a mapping")
    spec = FixedPrefixSpec.from_config(raw)
    routes = data_config.get("routes") or ()
    if not routes:
        raise ValueError("Formal prefix data requires data.routes")
    names = []
    for entry in routes:
        if not isinstance(entry, Mapping):
            raise TypeError("Every formal data route must be a mapping")
        name = str(entry.get("name", "")).upper()
        dataset_dir = str(entry.get("dataset_dir", "")).strip()
        if not name or not dataset_dir:
            raise ValueError("Every formal data route requires name and dataset_dir")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("Formal data route names must be unique")
    if tuple(names) != tuple(str(value).upper() for value in routing_names):
        raise ValueError("data.routes order must exactly match routing.routes order")
    package_value = str(raw.get("package_json", "")).strip()
    if package_value:
        package_path = Path(package_value)
        # The launcher checks this path on the execution host. Local config-only
        # tests may not have the remote release mounted, so validate it when
        # present and leave the host-path gate to the launcher otherwise.
        if package_path.is_file():
            package = json.loads(package_path.read_text(encoding="utf-8"))
            if package.get("sample_count_per_route") != spec.subset_size_per_route:
                raise ValueError("Formal JSON package sample count does not match the configured subset")
            package_routes = package.get("routes")
            balance = package.get("balance_by_subtask")
            balance_by_source = package.get("balance_by_source")
            source_route_counts = package.get("source_route_counts")
            if not isinstance(package_routes, Mapping) or not isinstance(balance, Mapping):
                raise ValueError("Formal JSON package must contain routes and balance_by_subtask")
            for route in names:
                rows = package_routes.get(route)
                counts = balance.get(route)
                if not isinstance(rows, list) or len(rows) != spec.subset_size_per_route:
                    raise ValueError(f"Formal JSON package has the wrong row count for {route}")
                if not isinstance(counts, Mapping) or sum(int(value) for value in counts.values()) != spec.subset_size_per_route:
                    raise ValueError(f"Formal JSON package has invalid balance counts for {route}")
                if isinstance(balance_by_source, Mapping) and isinstance(source_route_counts, Mapping):
                    route_balance = balance_by_source.get(route)
                    route_sources = source_route_counts.get(route)
                    if not isinstance(route_balance, Mapping) or not isinstance(route_sources, Mapping):
                        raise TypeError(f"Formal JSON package is missing source balance for {route}")
                    if sum(int(value) for value in route_sources.values()) != spec.subset_size_per_route:
                        raise ValueError(f"Formal JSON package has invalid source counts for {route}")
                    for source_route, source_counts in route_balance.items():
                        expected = int(route_sources.get(source_route, -1))
                        if expected < 0 or not isinstance(source_counts, Mapping):
                            raise ValueError(f"Formal JSON package has invalid source balance for {route}")
                        if sum(int(value) for value in source_counts.values()) != expected:
                            raise ValueError(f"Formal JSON package source balance total is invalid for {route}")
                        if source_counts and max(map(int, source_counts.values())) - min(map(int, source_counts.values())) > 1:
                            raise ValueError(f"Formal JSON package source balance is not even for {route}")
                elif counts and max(map(int, counts.values())) - min(map(int, counts.values())) > 1:
                    raise ValueError(f"Formal JSON package is not balanced for {route}")
                ids = [str(row.get("sample_id", "")) for row in rows if isinstance(row, Mapping)]
                if len(ids) != len(rows) or not all(ids) or len(set(ids)) != len(ids):
                    raise ValueError(f"Formal JSON package has invalid sample IDs for {route}")
                if any(
                    not isinstance(row, Mapping)
                    or str(row.get("route", "")).upper() != route
                    for row in rows
                ):
                    raise ValueError(f"Formal JSON package route mismatch for {route}")
                if isinstance(source_route_counts, Mapping) and isinstance(source_route_counts.get(route), Mapping):
                    actual_sources = Counter(
                        str(row.get("source_route") or row.get("route", "")).upper()
                        for row in rows
                        if isinstance(row, Mapping)
                    )
                    if dict(actual_sources) != {
                        str(key).upper(): int(value)
                        for key, value in source_route_counts[route].items()
                    }:
                        raise ValueError(f"Formal JSON package source-route counts mismatch for {route}")
    return spec


def build_formal_route_streams(
    data_config: Mapping[str, Any],
    *,
    routing_names: Sequence[str],
    process_index: int,
    num_processes: int,
    local_offsets: Mapping[str, int] | None = None,
) -> tuple[FixedPrefixSpec, tuple[FormalRouteStream, ...]]:
    """Load each reusable 3k package and return one disjoint stream per rank."""

    from src.teacher.data import RouteDataset

    spec = validate_formal_prefix_config(data_config, routing_names=routing_names)
    if num_processes != spec.expected_world_size:
        raise ValueError(
            f"Formal prefix requires world_size={spec.expected_world_size}, got {num_processes}"
        )
    if not 0 <= process_index < num_processes:
        raise ValueError("process_index is outside the distributed world")

    offsets = {str(key).upper(): int(value) for key, value in (local_offsets or {}).items()}
    streams = []
    for entry in data_config.get("routes") or ():
        route = str(entry["name"]).upper()
        local_offset = offsets.get(route, 0)
        if not 0 <= local_offset <= spec.local_subset_size:
            raise ValueError(f"{route}: resume offset is outside the fixed local package")
        dataset_dir = Path(str(entry["dataset_dir"]))
        dataset = RouteDataset(dataset_dir, route, expected_rows=spec.subset_size_per_route)
        raw_records = dataset.records(
            epoch=0,
            start_offset=local_offset,
            shard_index=process_index,
            num_shards=num_processes,
            limit=spec.local_subset_size - local_offset,
        )
        streams.append(
            FormalRouteStream(
                route=route,
                dataset_dir=str(dataset_dir),
                release_id=dataset.release.release_id,
                release_rows=dataset.release.rows,
                release_manifest_sha256=dataset.release.manifest_sha256,
                local_size=spec.local_subset_size,
                records=_prompt_records(
                    raw_records,
                    route=route,
                    process_index=process_index,
                    num_processes=num_processes,
                    local_offset=local_offset,
                ),
            )
        )
    return spec, tuple(streams)


def _prompt_records(
    rows: Iterator[dict[str, Any]],
    *,
    route: str,
    process_index: int,
    num_processes: int,
    local_offset: int,
) -> Iterator[PromptRecord]:
    seen: set[str] = set()
    for local_position, row in enumerate(rows, start=local_offset):
        sample_id = str(row.get("sample_id") or "")
        if not sample_id or sample_id in seen:
            raise ValueError(f"{route}: empty or duplicate sample_id {sample_id!r}")
        seen.add(sample_id)
        row_route = str(row.get("route") or "").upper()
        if row_route != route:
            raise ValueError(f"{route}: selected row has route {row_route}")
        references = tuple(row.get("reference_images") or ())
        reference_roles = list(row.get("reference_roles") or ())[: len(references)]
        yield PromptRecord(
            prompt=str(row.get("prompt") or ""),
            route=route,
            source_image=row.get("source_image"),
            reference_images=references,
            metadata=MappingProxyType(
                {
                    "sample_id": sample_id,
                    "reference_roles": reference_roles,
                    "source_dataset": row.get("dataset"),
                    "selection_rank": process_index,
                    "selection_local_position": local_position,
                    # All ranks at one global microbatch select the same
                    # teacher slot. The fixed local stream is evenly divisible
                    # by the E5-A teacher count, including after resume.
                    "hard_route_index": local_position,
                }
            ),
        )
