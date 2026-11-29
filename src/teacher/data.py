"""Deterministic streaming access to the frozen train-only Parquet releases."""

from __future__ import annotations

import hashlib
import json
import pickle
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any

from src.data.specialist_routing import read_ledger, stable_sample_id
from src.teacher.config import (
    SEED,
    DatasetSource,
    ExternalEditSource,
    ExternalMultiSource,
    ExternalParquetEditSource,
    ExternalParquetMultiSource,
)

TRAIN_ROWS = 100_000
COLUMNS = (
    "sample_id",
    "route",
    "split",
    "input_mode",
    "prompt",
    "subtask",
    "source_image",
    "target_image",
    "reference_images",
    "reference_roles",
    "dataset",
    "row_sha256",
    "release_id",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _parquet_files(dataset_dir: Path) -> tuple[Path, ...]:
    files = tuple(sorted((dataset_dir / "data").glob("train-*.parquet")))
    if not files:
        files = tuple(sorted(dataset_dir.glob("train-*.parquet")))
    if not files:
        raise FileNotFoundError(f"No train Parquet shards found below {dataset_dir}")
    return files


@dataclass(frozen=True)
class TrainRelease:
    route: str
    release_id: str
    rows: int
    seed: int
    shards: int
    content_root_sha256: str
    manifest_sha256: str
    release_json_sha256: str
    sha256sums_sha256: str
    components: tuple[dict[str, Any], ...] = ()


def load_train_release(
    dataset_dir: str | Path, route: str, *, expected_rows: int | None = None
) -> TrainRelease:
    """Validate the cheap, immutable part of a 100k release before every run.

    Full image-byte verification is intentionally performed by the release builder,
    not by every trainer startup. Here we bind training to the release metadata,
    exact shard set, and aggregate SHA256SUMS commitment.
    """

    root = Path(dataset_dir)
    if (root / "PUBLIC_DATASET.json").is_file():
        from src.data.public_hf import PublicRouteDataset
        return PublicRouteDataset(dataset_dir, route, expected_rows=expected_rows).release
    expected_rows = TRAIN_ROWS if expected_rows is None else expected_rows
    release_path = root / "RELEASE.json"
    lock_path = root / "BUILD_LOCK.json"
    sums_path = root / "SHA256SUMS"
    for path in (release_path, lock_path, sums_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    release = json.loads(release_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    expected = {
        "route": route,
        "rows": expected_rows,
        "seed": SEED,
    }
    for key, value in expected.items():
        if release.get(key) != value or lock.get(key) != value:
            raise ValueError(
                f"Train release {root} has inconsistent {key}: "
                f"release={release.get(key)!r}, lock={lock.get(key)!r}, expected={value!r}"
            )
    if release.get("release_id") != lock.get("release_id"):
        raise ValueError(f"Release ID mismatch below {root}")
    if release.get("manifest_sha256") != lock.get("manifest_sha256"):
        raise ValueError(f"Manifest SHA mismatch below {root}")

    sums: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest
    for name, path in (("RELEASE.json", release_path), ("BUILD_LOCK.json", lock_path)):
        if sums.get(name) != _file_sha256(path):
            raise ValueError(f"Metadata checksum mismatch: {root / name}")

    files = _parquet_files(root)
    shard_names = {f"data/{path.name}" for path in files}
    committed_shards = {name for name in sums if name.startswith("data/")}
    if shard_names != committed_shards:
        raise ValueError(f"Train shard set does not match SHA256SUMS below {root}")
    if len(files) != int(release.get("shards", -1)) or len(files) != int(lock.get("shards", -1)):
        raise ValueError(f"Train shard count mismatch below {root}")
    forbidden = tuple((root / "data").glob("dev-*.parquet")) + tuple(
        (root / "data").glob("test-*.parquet")
    )
    if forbidden:
        raise ValueError(f"Train-only release contains non-train shards: {forbidden[:3]}")

    return TrainRelease(
        route=route,
        release_id=str(release["release_id"]),
        rows=int(release["rows"]),
        seed=int(release["seed"]),
        shards=len(files),
        content_root_sha256=str(release["content_root_sha256"]),
        manifest_sha256=str(release["manifest_sha256"]),
        release_json_sha256=_file_sha256(release_path),
        sha256sums_sha256=_file_sha256(sums_path),
    )


class RouteDataset:
    def __new__(cls, dataset_dir, route, *, expected_rows=None):
        if (Path(dataset_dir) / "PUBLIC_DATASET.json").is_file():
            from src.data.public_hf import PublicRouteDataset
            return PublicRouteDataset(dataset_dir, route, expected_rows=expected_rows)
        return super().__new__(cls)

    """Stream one immutable train-only route package."""

    def __init__(
        self, dataset_dir: str | Path, route: str, *, expected_rows: int | None = None
    ):
        self.dataset_dir = Path(dataset_dir)
        self.route = route
        self.release = load_train_release(
            self.dataset_dir, route, expected_rows=expected_rows
        )
        self.files = _parquet_files(self.dataset_dir)

    def records(
        self,
        *,
        epoch: int = 0,
        limit: int | None = None,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
        columns: Iterable[str] = COLUMNS,
        require_all_columns: bool = False,
    ) -> Iterator[dict[str, Any]]:
        import pyarrow.parquet as pq

        requested_columns = tuple(columns)
        files = sorted(
            self.files,
            key=lambda path: hashlib.sha256(
                f"{SEED}:epoch:{epoch}:{path.name}".encode()
            ).hexdigest(),
        )
        if start_offset < 0:
            raise ValueError("start_offset must be non-negative")
        if num_shards <= 0 or not 0 <= shard_index < num_shards:
            raise ValueError("Invalid dataset shard")
        train_position = 0
        matched = 0
        yielded = 0
        for file in files:
            parquet = pq.ParquetFile(file)
            row_groups = sorted(
                range(parquet.num_row_groups),
                key=lambda index: hashlib.sha256(
                    f"{SEED}:epoch:{epoch}:{file.name}:{index}".encode()
                ).hexdigest(),
            )
            for row_group in row_groups:
                available = set(parquet.schema_arrow.names)
                missing = set(requested_columns) - available
                if missing and require_all_columns:
                    raise ValueError(f"Missing release columns in {file}: {sorted(missing)}")
                selected_columns = [
                    column for column in requested_columns if column in available
                ]
                table = parquet.read_row_group(row_group, columns=selected_columns)
                rows = table.to_pylist()
                rows.sort(
                    key=lambda row: hashlib.sha256(
                        f"{SEED}:epoch:{epoch}:{row['sample_id']}".encode()
                    ).hexdigest()
                )
                for row in rows:
                    belongs_to_shard = train_position % num_shards == shard_index
                    train_position += 1
                    if not belongs_to_shard:
                        continue
                    sample_id = str(row["sample_id"])
                    if row["route"] != self.route:
                        raise ValueError(f"Route mismatch for {sample_id}: {row['route']}")
                    if row["split"] != "train":
                        raise ValueError(f"Non-train record in train-only release: {sample_id}")
                    if str(row["release_id"]) != self.release.release_id:
                        raise ValueError(f"Release mismatch for {sample_id}")
                    if matched < start_offset:
                        matched += 1
                        continue
                    yield row
                    matched += 1
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return


def _aggregate_release(route: str, datasets: tuple[RouteDataset, ...]) -> TrainRelease:
    components = tuple(
        {
            "route": dataset.release.route,
            "dataset_dir": str(dataset.dataset_dir),
            "release_id": dataset.release.release_id,
            "rows": dataset.release.rows,
            "content_root_sha256": dataset.release.content_root_sha256,
            "manifest_sha256": dataset.release.manifest_sha256,
            "release_json_sha256": dataset.release.release_json_sha256,
            "sha256sums_sha256": dataset.release.sha256sums_sha256,
        }
        for dataset in datasets
    )
    canonical = json.dumps(
        components,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()

    def field_digest(field: str) -> str:
        values = json.dumps(
            [(component["route"], component[field]) for component in components],
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(values).hexdigest()

    return TrainRelease(
        route=route,
        release_id=f"mixture-{digest[:16]}",
        rows=sum(dataset.release.rows for dataset in datasets),
        seed=SEED,
        shards=sum(dataset.release.shards for dataset in datasets),
        content_root_sha256=field_digest("content_root_sha256"),
        manifest_sha256=field_digest("manifest_sha256"),
        release_json_sha256=field_digest("release_json_sha256"),
        sha256sums_sha256=field_digest("sha256sums_sha256"),
        components=components,
    )


class CompositeRouteDataset:
    """Deterministically interleave multiple immutable 100k route releases."""

    def __init__(self, sources: tuple[DatasetSource, ...], route: str):
        if len(sources) < 2:
            raise ValueError("CompositeRouteDataset requires at least two sources")
        self.route = route
        self.datasets = tuple(RouteDataset(source.dataset_dir, source.route) for source in sources)
        self.release = _aggregate_release(route, self.datasets)

    def records(
        self,
        *,
        epoch: int = 0,
        limit: int | None = None,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
    ) -> Iterator[dict[str, Any]]:
        if start_offset < 0:
            raise ValueError("start_offset must be non-negative")
        if num_shards <= 0 or not 0 <= shard_index < num_shards:
            raise ValueError("Invalid dataset shard")
        ordered = sorted(
            self.datasets,
            key=lambda dataset: hashlib.sha256(
                f"{SEED}:mixture:{epoch}:{dataset.route}:{dataset.release.release_id}".encode()
            ).hexdigest(),
        )
        active = [
            iter(
                dataset.records(
                    epoch=epoch,
                    shard_index=shard_index,
                    num_shards=num_shards,
                )
            )
            for dataset in ordered
        ]
        matched = 0
        yielded = 0
        while active:
            next_active = []
            for iterator in active:
                try:
                    row = next(iterator)
                except StopIteration:
                    continue
                next_active.append(iterator)
                if matched < start_offset:
                    matched += 1
                    continue
                yield row
                matched += 1
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
            active = next_active


TrainingDataset = RouteDataset | CompositeRouteDataset


@dataclass(frozen=True)
class TarMember:
    """A zero-copy pointer to an image member inside an indexed tar archive."""

    tar_path: str
    offset: int
    size: int
    member: str


def _stat_commit(paths: list[Path]) -> str:
    payload = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in sorted(paths)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _read_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        first = handle.read(1)
        handle.seek(0)
        if first == "[":
            rows = json.load(handle)
        else:
            rows = [json.loads(line) for line in handle if line.strip()]
    if not isinstance(rows, list):
        raise TypeError(f"External edit shard must contain records: {path}")
    return rows


def _route_map(source: Any) -> dict[str, str] | None:
    if source.route_ledger is None:
        return None
    if not source.route_ledger.is_file():
        raise FileNotFoundError(source.route_ledger)
    selected = {
        row.sample_id: row.route
        for row in read_ledger(source.route_ledger)
        if row.source_dataset == source.name and row.source_revision == source.source_revision
        and row.route in source.allowed_routes
    }
    if not selected:
        raise ValueError(f"{source.name}: route ledger has no rows for pinned source revision")
    if len(selected) != source.rows:
        raise ValueError(
            f"{source.name}: route ledger selected rows={len(selected)}, "
            f"declared rows={source.rows}"
        )
    return selected


def _ledger_sample_id(source: Any, locator: dict[str, Any]) -> str:
    return stable_sample_id(source.name, source.source_revision, locator)


def _ledger_sample_id_for_json_row(
    source: Any,
    locator: dict[str, Any],
    raw: dict[str, Any],
    routes: dict[str, str] | None,
) -> str:
    """Use an exact release-bound UID for normalized JSON, otherwise the raw locator."""

    uid = str(raw.get("uid") or "")
    if routes is not None and uid in routes:
        return uid
    return _ledger_sample_id(source, locator)


class IndexedTarEditDataset:
    """Stream one DATA.md edit corpus without copying image bytes from HDFS."""

    def __init__(self, source: ExternalEditSource):
        self.source = source
        self.files = tuple(Path(path) for path in sorted(glob(source.json_pattern)))
        if not self.files:
            raise FileNotFoundError(f"No JSON shards match {source.json_pattern}")
        if not source.tar_index.is_file():
            raise FileNotFoundError(source.tar_index)
        self._index: dict[str, tuple[str, int, int]] | None = None
        self._validated_tars: set[str] = set()
        self._routes = _route_map(source)

    def _load_index(self) -> dict[str, tuple[str, int, int]]:
        if self._index is None:
            with self.source.tar_index.open("rb") as handle:
                value = pickle.load(handle)
            if not isinstance(value, dict) or not value:
                raise ValueError(f"Invalid tar index: {self.source.tar_index}")
            self._index = value
        return self._index

    def _member(self, key: str) -> TarMember:
        value = self._load_index().get(key)
        if value is None:
            raise KeyError(f"{self.source.name}: image is absent from tar index: {key}")
        tar_path, offset, size = value
        if tar_path not in self._validated_tars:
            if not Path(tar_path).is_file():
                raise FileNotFoundError(
                    f"{self.source.name}: indexed tar is not mounted: {tar_path}"
                )
            self._validated_tars.add(tar_path)
        return TarMember(str(tar_path), int(offset), int(size), key)

    def validate_first_record(self) -> None:
        for path in self.files:
            for row in _read_json_records(path):
                source = row.get("input_image")
                if source is None:
                    values = row.get("input_images") or []
                    source = values[0] if values else None
                target = row.get("output_image")
                prompt = str(row.get("instruction") or "").strip()
                if not source or not target or not prompt:
                    continue
                self._member(str(source))
                self._member(str(target))
                return
        raise ValueError(f"{self.source.name}: no valid edit records")

    def records(
        self,
        *,
        epoch: int,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
        owner_overrides: dict[int, int] | None = None,
    ) -> Iterator[dict[str, Any]]:
        files = sorted(
            self.files,
            key=lambda path: hashlib.sha256(
                f"{SEED}:external:{epoch}:{self.source.name}:{path.name}".encode()
            ).hexdigest(),
        )
        raw_position = 0
        valid_position = 0
        selected_position = 0
        invalid_rows = 0
        matched = 0
        for path in files:
            rows = list(enumerate(_read_json_records(path)))
            random.Random(f"{SEED}:{epoch}:{self.source.name}:{path.name}").shuffle(rows)
            for row_index, raw in rows:
                raw_position += 1
                source = raw.get("input_image")
                if source is None:
                    values = raw.get("input_images") or []
                    source = values[0] if values else None
                target = raw.get("output_image")
                prompt = str(raw.get("instruction") or "").strip()
                if not source or not target or not prompt:
                    invalid_rows += 1
                    continue
                valid_position += 1
                locator = {"file": str(path), "row": row_index}
                sample_id = (
                    _ledger_sample_id_for_json_row(
                        self.source, locator, raw, self._routes
                    )
                    if self._routes is not None
                    else str(raw.get("uid") or f"{self.source.name}-{valid_position + 1}")
                )
                if self._routes is not None:
                    assigned_route = self._routes.get(sample_id)
                    if assigned_route is None:
                        continue
                owner = (
                    owner_overrides.get(selected_position, selected_position % num_shards)
                    if owner_overrides is not None
                    else selected_position % num_shards
                )
                if not 0 <= owner < num_shards:
                    raise ValueError(f"Invalid owner override {owner} for {num_shards} shards")
                belongs = owner == shard_index
                selected_position += 1
                if not belongs:
                    continue
                if matched < start_offset:
                    matched += 1
                    continue
                yield {
                    "sample_id": sample_id,
                    "route": (
                        self.source.allowed_routes[0] if self._routes is not None else "GENERAL-I2I"
                    ),
                    "split": "train",
                    "input_mode": "i2i",
                    "prompt": prompt,
                    "source_image": self._member(str(source)),
                    "target_image": self._member(str(target)),
                    "reference_images": [],
                    "reference_roles": [],
                    "external_dataset": self.source.name,
                }
                matched += 1
        expected = selected_position if self._routes is not None else valid_position
        if expected != self.source.rows:
            raise ValueError(
                f"{self.source.name}: declared selected rows={self.source.rows}, "
                f"selected rows={selected_position}, JSON valid rows={valid_position}, "
                f"raw rows={raw_position}, "
                f"skipped invalid rows={invalid_rows}"
            )


class CompositeExternalEditDataset:
    """Deterministically interleave all requested indexed edit corpora once."""

    def __init__(self, sources: tuple[ExternalEditSource, ...], route: str):
        self.route = route
        self.datasets = tuple(IndexedTarEditDataset(source) for source in sources)
        components = tuple(
            {
                "name": dataset.source.name,
                "json_pattern": dataset.source.json_pattern,
                "tar_index": str(dataset.source.tar_index),
                "rows": dataset.source.rows,
                "json_stat_sha256": _stat_commit(list(dataset.files)),
                "tar_index_stat_sha256": _stat_commit([dataset.source.tar_index]),
            }
            for dataset in self.datasets
        )
        digest = hashlib.sha256(
            json.dumps(components, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.release = TrainRelease(
            route=route,
            release_id=f"external-edit-{digest[:16]}",
            rows=sum(source.rows for source in sources),
            seed=SEED,
            shards=sum(len(dataset.files) for dataset in self.datasets),
            content_root_sha256=digest,
            manifest_sha256=digest,
            release_json_sha256=digest,
            sha256sums_sha256=digest,
            components=components,
        )

    def validate_first_records(self) -> None:
        for dataset in self.datasets:
            dataset.validate_first_record()

    def records(
        self,
        *,
        epoch: int = 0,
        limit: int | None = None,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
    ) -> Iterator[dict[str, Any]]:
        ordered = sorted(
            self.datasets,
            key=lambda dataset: hashlib.sha256(
                f"{SEED}:external-mixture:{epoch}:{dataset.source.name}".encode()
            ).hexdigest(),
        )
        owner_overrides, local_rows = _balanced_tail_owner_overrides(
            tuple(dataset.source.rows for dataset in ordered),
            num_shards,
        )
        active = [
            iter(
                dataset.records(
                    epoch=epoch,
                    shard_index=shard_index,
                    num_shards=num_shards,
                    owner_overrides=owner_overrides[index],
                )
            )
            for index, dataset in enumerate(ordered)
        ]
        matched = 0
        yielded = 0
        while active:
            next_active = []
            for iterator in active:
                try:
                    row = next(iterator)
                except StopIteration:
                    continue
                next_active.append(iterator)
                if matched < start_offset:
                    matched += 1
                    continue
                yield row
                matched += 1
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
            active = next_active
        if limit is None and matched != local_rows[shard_index]:
            raise RuntimeError(
                f"External edit mixture shard {shard_index} yielded {matched} rows; "
                f"expected {local_rows[shard_index]}"
            )


def _balanced_tail_owner_overrides(
    row_counts: tuple[int, ...],
    num_shards: int,
) -> tuple[tuple[dict[int, int], ...], tuple[int, ...]]:
    """Rebalance only tail rows so a source mixture has exact global DDP shards.

    Each external corpus historically used ``position % num_shards`` independently.
    Source-level remainders therefore accumulated on low-numbered ranks even when the
    *mixture* size divided exactly by the world size.  Keep every existing ownership
    decision except the minimum number of tail records needed to match the ownership
    of one globally sharded stream.  No row is duplicated or dropped.
    """
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if any(rows < 0 for rows in row_counts):
        raise ValueError("row counts must be non-negative")
    total_rows = sum(row_counts)
    quotient, remainder = divmod(total_rows, num_shards)
    targets = tuple(quotient + int(rank < remainder) for rank in range(num_shards))
    current = [
        sum(max(0, (rows + num_shards - 1 - rank) // num_shards) for rows in row_counts)
        for rank in range(num_shards)
    ]
    excess = [current[rank] - targets[rank] for rank in range(num_shards)]
    recipients = [rank for rank, value in enumerate(excess) for _ in range(max(0, -value))]
    overrides: list[dict[int, int]] = [{} for _ in row_counts]
    recipient_index = 0
    for donor, value in enumerate(excess):
        needed = max(0, value)
        for dataset_index in range(len(row_counts) - 1, -1, -1):
            rows = row_counts[dataset_index]
            position = rows - 1 - ((rows - 1 - donor) % num_shards) if rows else -1
            while needed and position >= 0:
                overrides[dataset_index][position] = recipients[recipient_index]
                recipient_index += 1
                needed -= 1
                position -= num_shards
            if not needed:
                break
        if needed:
            raise RuntimeError(f"Cannot rebalance {needed} rows from shard {donor}")
    if recipient_index != len(recipients):
        raise RuntimeError("Shard rebalance donor/recipient mismatch")
    return tuple(overrides), targets


class IndexedTarMultiImageDataset:
    """Stream one multi-reference generation corpus from indexed HDFS tars."""

    def __init__(self, source: ExternalMultiSource, route: str):
        self.source = source
        self.route = route
        self.files = tuple(Path(path) for path in sorted(glob(source.json_pattern)))
        if not self.files:
            raise FileNotFoundError(f"No JSON shards match {source.json_pattern}")
        if not source.tar_index.is_file():
            raise FileNotFoundError(source.tar_index)
        self._index: dict[str, tuple[str, int, int]] | None = None
        self._validated_tars: set[str] = set()
        self._routes = _route_map(source)
        component = {
            "name": source.name,
            "json_pattern": source.json_pattern,
            "tar_index": str(source.tar_index),
            "rows": source.rows,
            "json_stat_sha256": _stat_commit(list(self.files)),
            "tar_index_stat_sha256": _stat_commit([source.tar_index]),
        }
        digest = hashlib.sha256(
            json.dumps(component, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.release = TrainRelease(
            route=route,
            release_id=f"external-multi-{digest[:16]}",
            rows=source.rows,
            seed=SEED,
            shards=len(self.files),
            content_root_sha256=digest,
            manifest_sha256=digest,
            release_json_sha256=digest,
            sha256sums_sha256=digest,
            components=(component,),
        )

    def _load_index(self) -> dict[str, tuple[str, int, int]]:
        if self._index is None:
            with self.source.tar_index.open("rb") as handle:
                value = pickle.load(handle)
            if not isinstance(value, dict) or not value:
                raise ValueError(f"Invalid tar index: {self.source.tar_index}")
            self._index = value
        return self._index

    def _member(self, key: str) -> TarMember:
        value = self._load_index().get(key)
        if value is None:
            raise KeyError(f"{self.source.name}: image is absent from tar index: {key}")
        tar_path, offset, size = value
        if tar_path not in self._validated_tars:
            if not Path(tar_path).is_file():
                raise FileNotFoundError(
                    f"{self.source.name}: indexed tar is not mounted: {tar_path}"
                )
            self._validated_tars.add(tar_path)
        return TarMember(str(tar_path), int(offset), int(size), key)

    @staticmethod
    def _prompt(row: dict[str, Any]) -> str:
        for turn in row.get("conversations") or ():
            if turn.get("from") == "human":
                return str(turn.get("value") or "").strip()
        return str(row.get("instruction") or "").strip()

    @classmethod
    def _fields(cls, row: dict[str, Any]) -> tuple[list[str], str | None, str]:
        images = row.get("image") or row.get("input_images") or ()
        if isinstance(images, str):
            images = [images]
        references = [str(value) for value in images if value]
        target = row.get("target_image") or row.get("output_image")
        return references, str(target) if target else None, cls._prompt(row)

    def validate_first_record(self) -> None:
        for path in self.files:
            for row in _read_json_records(path):
                references, target, prompt = self._fields(row)
                if len(references) < 2 or not target or not prompt:
                    continue
                for reference in references:
                    self._member(reference)
                self._member(target)
                return
        raise ValueError(f"{self.source.name}: no valid multi-image records")

    def records(
        self,
        *,
        epoch: int,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        files = sorted(
            self.files,
            key=lambda path: hashlib.sha256(
                f"{SEED}:external-multi:{epoch}:{self.source.name}:{path.name}".encode()
            ).hexdigest(),
        )
        valid_position = 0
        selected_position = 0
        raw_position = 0
        invalid_rows = 0
        matched = 0
        yielded = 0
        for path in files:
            rows = list(enumerate(_read_json_records(path)))
            random.Random(f"{SEED}:{epoch}:{self.source.name}:{path.name}").shuffle(rows)
            for row_index, raw in rows:
                raw_position += 1
                references, target, prompt = self._fields(raw)
                if len(references) < 2 or not target or not prompt:
                    invalid_rows += 1
                    continue
                valid_position += 1
                locator = {"file": str(path), "row": row_index}
                sample_id = (
                    _ledger_sample_id_for_json_row(
                        self.source, locator, raw, self._routes
                    )
                    if self._routes is not None
                    else str(raw.get("uid") or f"{self.source.name}-{valid_position + 1}")
                )
                if self._routes is not None:
                    assigned_route = self._routes.get(sample_id)
                    if assigned_route is None:
                        continue
                belongs = selected_position % num_shards == shard_index
                selected_position += 1
                if not belongs:
                    continue
                if matched < start_offset:
                    matched += 1
                    continue
                yield {
                    "sample_id": sample_id,
                    "route": self.route,
                    "split": "train",
                    "input_mode": "mi2i",
                    "prompt": prompt,
                    "source_image": None,
                    "target_image": self._member(target),
                    "reference_images": [self._member(value) for value in references],
                    "reference_roles": [
                        f"image_{index}" for index in range(1, len(references) + 1)
                    ],
                    "external_dataset": self.source.name,
                }
                matched += 1
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
        expected = selected_position if self._routes is not None else valid_position
        if expected != self.source.rows:
            raise ValueError(
                f"{self.source.name}: declared selected rows={self.source.rows}, "
                f"selected rows={selected_position}, JSON valid rows={valid_position}, "
                f"raw rows={raw_position}, "
                f"skipped invalid rows={invalid_rows}"
            )


class ParquetEditDataset:
    """Stream an audited I2I Parquet corpus without copying embedded images."""

    def __init__(self, source: ExternalParquetEditSource, route: str):
        self.source = source
        self.route = route
        self._routes = _route_map(source)
        if not source.parquet_root.is_dir():
            raise FileNotFoundError(source.parquet_root)
        if not source.audit_index.is_file():
            raise FileNotFoundError(source.audit_index)
        raw = json.loads(source.audit_index.read_text(encoding="utf-8"))
        if raw.get("version") != 1 or not raw.get("complete"):
            raise ValueError(f"Incomplete Parquet edit audit: {source.audit_index}")
        files = raw.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"{source.name}: audit has no files")
        selected_start = 0
        normalized = []
        for entry in files:
            path = source.parquet_root / str(entry["path"])
            if not path.is_file() or path.stat().st_size != int(entry["size"]):
                raise FileNotFoundError(f"{source.name}: incomplete Parquet shard: {path}")
            valid_indices = [int(value) for value in entry.get("valid_indices") or ()]
            if len(valid_indices) != int(entry["valid_rows"]):
                raise ValueError(f"{source.name}: invalid valid_indices for {path}")
            selected_indices = []
            for raw_index in valid_indices:
                locator = {"file": str(entry["path"]), "row": raw_index}
                sample_id = _ledger_sample_id(source, locator)
                if self._routes is None:
                    selected_indices.append(raw_index)
                    continue
                assigned_route = self._routes.get(sample_id)
                if assigned_route is None:
                    continue
                if assigned_route in source.allowed_routes:
                    selected_indices.append(raw_index)
            selected_end = selected_start + len(selected_indices)
            normalized.append(
                {
                    **entry,
                    "absolute_path": path,
                    "selected_indices": selected_indices,
                    "selected_start": selected_start,
                    "selected_end": selected_end,
                }
            )
            selected_start = selected_end
        if selected_start != source.rows:
            raise ValueError(
                f"{source.name}: config rows={source.rows}, route-selected rows={selected_start}"
            )
        self.files = tuple(normalized)
        audit_sha256 = _file_sha256(source.audit_index)
        component = {
            "name": source.name,
            "parquet_root": str(source.parquet_root),
            "audit_index": str(source.audit_index),
            "rows": source.rows,
            "audit_sha256": audit_sha256,
            "snapshot_revision": raw.get("snapshot_revision"),
            "manifest_sha256": raw.get("manifest_sha256"),
        }
        digest = hashlib.sha256(
            json.dumps(component, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.release = TrainRelease(
            route=route,
            release_id=f"external-parquet-edit-{digest[:16]}",
            rows=source.rows,
            seed=SEED,
            shards=len(self.files),
            content_root_sha256=digest,
            manifest_sha256=str(raw.get("manifest_sha256") or digest),
            release_json_sha256=audit_sha256,
            sha256sums_sha256=str(raw.get("manifest_sha256") or digest),
            components=(component,),
        )

    def rows_for_shard(self, shard_index: int, num_shards: int) -> int:
        start = self.source.rows * shard_index // num_shards
        end = self.source.rows * (shard_index + 1) // num_shards
        return end - start

    def validate_first_record(self) -> None:
        try:
            row = next(self.records(epoch=0, limit=1))
        except StopIteration as error:
            raise ValueError(f"{self.source.name}: no valid edit records") from error
        if not row["source_image"] or not row["target_image"] or not row["prompt"]:
            raise ValueError(f"{self.source.name}: malformed first audited record")

    def records(
        self,
        *,
        epoch: int,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        import pyarrow.parquet as pq

        if num_shards <= 0 or not 0 <= shard_index < num_shards:
            raise ValueError("Invalid dataset shard")
        shard_start = self.source.rows * shard_index // num_shards
        shard_end = self.source.rows * (shard_index + 1) // num_shards
        selected_entries = []
        for entry in self.files:
            overlap_start = max(shard_start, int(entry["selected_start"]))
            overlap_end = min(shard_end, int(entry["selected_end"]))
            if overlap_start >= overlap_end:
                continue
            local_start = overlap_start - int(entry["selected_start"])
            local_end = overlap_end - int(entry["selected_start"])
            selected_entries.append((entry, set(entry["selected_indices"][local_start:local_end])))
        random.Random(f"{SEED}:parquet-edit:{epoch}:{shard_index}:{self.source.name}").shuffle(
            selected_entries
        )
        matched = 0
        yielded = 0
        columns = ["source_image", "edited_image", "edit_instruction"]
        for entry, selected in selected_entries:
            raw_position = 0
            parquet = pq.ParquetFile(entry["absolute_path"])
            for batch in parquet.iter_batches(batch_size=16, columns=columns):
                values = batch.to_pydict()
                order = list(range(batch.num_rows))
                random.Random(
                    f"{SEED}:parquet-edit-batch:{epoch}:{entry['path']}:{raw_position}"
                ).shuffle(order)
                for batch_position in order:
                    row_position = raw_position + batch_position
                    if row_position not in selected:
                        continue
                    if matched < start_offset:
                        matched += 1
                        continue
                    locator = {"file": str(entry["path"]), "row": row_position}
                    yield {
                        "sample_id": _ledger_sample_id(self.source, locator),
                        "route": self.route,
                        "split": "train",
                        "input_mode": "i2i",
                        "prompt": str(values["edit_instruction"][batch_position]).strip(),
                        "source_image": {"bytes": values["source_image"][batch_position]},
                        "target_image": {"bytes": values["edited_image"][batch_position]},
                        "reference_images": [],
                        "reference_roles": [],
                        "external_dataset": self.source.name,
                    }
                    matched += 1
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
                raw_position += batch.num_rows


class ParquetMultiImageDataset:
    """Stream an audited embedded-image Parquet corpus without duplicating image bytes.

    The audit index gives every file a contiguous range in the valid-row space. DDP
    ranks receive contiguous global ranges, so only the at-most seven boundary files
    are read by two ranks; all other 5-GiB MICo shards are read exactly once globally.
    """

    def __init__(self, source: ExternalParquetMultiSource, route: str):
        self.source = source
        self.route = route
        self._routes = _route_map(source)
        if not source.parquet_root.is_dir():
            raise FileNotFoundError(source.parquet_root)
        if not source.audit_index.is_file():
            raise FileNotFoundError(source.audit_index)
        raw = json.loads(source.audit_index.read_text(encoding="utf-8"))
        if raw.get("version") not in {1, 2} or not raw.get("complete"):
            raise ValueError(f"Incomplete Parquet multi-image audit: {source.audit_index}")
        audited_valid_rows = int(raw.get("valid_rows", -1))
        if self._routes is None and audited_valid_rows != source.rows:
            raise ValueError(
                f"{source.name}: config rows={source.rows}, "
                f"audit valid_rows={raw.get('valid_rows')}"
            )
        files = raw.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"{source.name}: audit has no files")
        expected_audit_start = 0
        selected_start = 0
        normalized = []
        for entry in files:
            path = source.parquet_root / str(entry["path"])
            valid_rows = int(entry["valid_rows"])
            start = int(entry["valid_start"])
            end = int(entry["valid_end"])
            if start != expected_audit_start or end - start != valid_rows:
                raise ValueError(f"{source.name}: non-contiguous audit range for {path}")
            if not path.is_file() or path.stat().st_size != int(entry["size"]):
                raise FileNotFoundError(f"{source.name}: incomplete Parquet shard: {path}")
            valid_indices = entry.get("valid_indices")
            if valid_indices is not None and len(valid_indices) != valid_rows:
                raise ValueError(f"{source.name}: invalid valid_indices for {path}")
            raw_indices = (
                [int(value) for value in valid_indices]
                if valid_indices is not None
                else list(range(int(entry["raw_rows"])))
            )
            if self._routes is not None:
                selected_indices = []
                for raw_index in raw_indices:
                    locator = {"file": str(entry["path"]), "row": raw_index}
                    sample_id = _ledger_sample_id(source, locator)
                    assigned_route = self._routes.get(sample_id)
                    if assigned_route is None:
                        continue
                    if assigned_route in source.allowed_routes:
                        selected_indices.append(raw_index)
            else:
                selected_indices = raw_indices
            selected_end = selected_start + len(selected_indices)
            normalized.append(
                {
                    **entry,
                    "absolute_path": path,
                    "selected_indices": selected_indices,
                    "selected_start": selected_start,
                    "selected_end": selected_end,
                }
            )
            selected_start = selected_end
            expected_audit_start = end
        if expected_audit_start != audited_valid_rows:
            raise ValueError(f"{source.name}: audit ranges do not cover audited rows")
        if selected_start != source.rows:
            raise ValueError(
                f"{source.name}: config rows={source.rows}, route-selected rows={selected_start}"
            )
        self.files = tuple(normalized)
        audit_sha256 = _file_sha256(source.audit_index)
        component = {
            "name": source.name,
            "parquet_root": str(source.parquet_root),
            "audit_index": str(source.audit_index),
            "rows": source.rows,
            "audit_sha256": audit_sha256,
            "snapshot_revision": raw.get("snapshot_revision"),
            "manifest_sha256": raw.get("manifest_sha256"),
        }
        digest = hashlib.sha256(
            json.dumps(component, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.release = TrainRelease(
            route=route,
            release_id=f"external-parquet-multi-{digest[:16]}",
            rows=source.rows,
            seed=SEED,
            shards=len(self.files),
            content_root_sha256=digest,
            manifest_sha256=str(raw.get("manifest_sha256") or digest),
            release_json_sha256=audit_sha256,
            sha256sums_sha256=str(raw.get("manifest_sha256") or digest),
            components=(component,),
        )

    def rows_for_shard(self, shard_index: int, num_shards: int) -> int:
        start = self.source.rows * shard_index // num_shards
        end = self.source.rows * (shard_index + 1) // num_shards
        return end - start

    def validate_first_record(self) -> None:
        try:
            row = next(self.records(epoch=0, limit=1))
        except StopIteration as error:
            raise ValueError(f"{self.source.name}: no valid multi-image records") from error
        if len(row["reference_images"]) < 2 or not row["prompt"]:
            raise ValueError(f"{self.source.name}: malformed first audited record")

    @staticmethod
    def _selected_raw_indices(entry: dict[str, Any], local_start: int, local_end: int) -> set[int]:
        return {int(value) for value in entry["selected_indices"][local_start:local_end]}

    def records(
        self,
        *,
        epoch: int,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        import pyarrow.parquet as pq

        if num_shards <= 0 or not 0 <= shard_index < num_shards:
            raise ValueError("Invalid dataset shard")
        shard_start = self.source.rows * shard_index // num_shards
        shard_end = self.source.rows * (shard_index + 1) // num_shards
        selected_entries = []
        for entry in self.files:
            overlap_start = max(shard_start, int(entry["selected_start"]))
            overlap_end = min(shard_end, int(entry["selected_end"]))
            if overlap_start >= overlap_end:
                continue
            local_start = overlap_start - int(entry["selected_start"])
            local_end = overlap_end - int(entry["selected_start"])
            selected_entries.append((entry, local_start, local_end))
        random.Random(f"{SEED}:parquet-multi:{epoch}:{shard_index}:{self.source.name}").shuffle(
            selected_entries
        )

        matched = 0
        yielded = 0
        for entry, local_start, local_end in selected_entries:
            selected = self._selected_raw_indices(entry, local_start, local_end)
            input_column = str(entry["input_column"])
            output_column = str(entry["output_column"])
            columns = [input_column, output_column, "instruction"]
            raw_position = 0
            parquet = pq.ParquetFile(entry["absolute_path"])
            for batch in parquet.iter_batches(batch_size=16, columns=columns):
                values = batch.to_pydict()
                order = list(range(batch.num_rows))
                random.Random(
                    f"{SEED}:parquet-multi-batch:{epoch}:{entry['path']}:{raw_position}"
                ).shuffle(order)
                for batch_position in order:
                    row_position = raw_position + batch_position
                    if row_position not in selected:
                        continue
                    if matched < start_offset:
                        matched += 1
                        continue
                    references = list(values[input_column][batch_position] or ())
                    target = values[output_column][batch_position]
                    prompt = str(values["instruction"][batch_position] or "").strip()
                    locator = {"file": str(entry["path"]), "row": row_position}
                    yield {
                        "sample_id": (
                            _ledger_sample_id(self.source, locator)
                            if self._routes is not None
                            else f"{self.source.name}-{Path(entry['path']).stem}-{row_position}"
                        ),
                        "route": self.route,
                        "split": "train",
                        "input_mode": "mi2i",
                        "prompt": prompt,
                        "source_image": None,
                        "target_image": {"bytes": target},
                        "reference_images": [{"bytes": value} for value in references],
                        "reference_roles": [
                            f"image_{index}" for index in range(1, len(references) + 1)
                        ],
                        "external_dataset": self.source.name,
                    }
                    matched += 1
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
                raw_position += batch.num_rows


class FullyShuffledCompositeDataset:
    """Globally shuffle a fixed mixture while retaining streaming image reads."""

    def __init__(self, datasets: tuple[Any, ...], route: str):
        if len(datasets) < 2:
            raise ValueError("FullyShuffledCompositeDataset requires at least two sources")
        self.datasets = datasets
        self.route = route
        components = tuple(
            {
                "route": dataset.release.route,
                "release_id": dataset.release.release_id,
                "rows": dataset.release.rows,
                "content_root_sha256": dataset.release.content_root_sha256,
                "manifest_sha256": dataset.release.manifest_sha256,
            }
            for dataset in datasets
        )
        digest = hashlib.sha256(
            json.dumps(components, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.release = TrainRelease(
            route=route,
            release_id=f"full-mixture-{digest[:16]}",
            rows=sum(dataset.release.rows for dataset in datasets),
            seed=SEED,
            shards=sum(dataset.release.shards for dataset in datasets),
            content_root_sha256=digest,
            manifest_sha256=digest,
            release_json_sha256=digest,
            sha256sums_sha256=digest,
            components=components,
        )

    def validate_first_records(self) -> None:
        for dataset in self.datasets:
            validate = getattr(dataset, "validate_first_record", None)
            if validate is not None:
                validate()

    def records(
        self,
        *,
        epoch: int = 0,
        limit: int | None = None,
        start_offset: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
    ) -> Iterator[dict[str, Any]]:
        if start_offset < 0:
            raise ValueError("start_offset must be non-negative")
        if num_shards <= 0 or not 0 <= shard_index < num_shards:
            raise ValueError("Invalid dataset shard")
        iterators = [
            iter(
                dataset.records(
                    epoch=epoch,
                    shard_index=shard_index,
                    num_shards=num_shards,
                )
            )
            for dataset in self.datasets
        ]
        local_counts: list[list[int]] = []
        for rank in range(num_shards):
            counts = []
            for dataset in self.datasets:
                rows_for_shard = getattr(dataset, "rows_for_shard", None)
                counts.append(
                    rows_for_shard(rank, num_shards)
                    if rows_for_shard is not None
                    else max(
                        0,
                        (dataset.release.rows + num_shards - 1 - rank) // num_shards,
                    )
                )
            local_counts.append(counts)

        schedules: list[list[int]] = []
        for rank, counts in enumerate(local_counts):
            rank_schedule: list[int] = []
            for index, local_rows in enumerate(counts):
                rank_schedule.extend([index] * local_rows)
            random.Random(
                f"{SEED}:full-mixture:{epoch}:{rank}:{self.release.release_id}"
            ).shuffle(rank_schedule)
            schedules.append(rank_schedule)

        quotient, remainder = divmod(self.release.rows, num_shards)
        targets = [quotient + int(rank < remainder) for rank in range(num_shards)]
        recipients = [
            rank
            for rank in range(num_shards)
            for _ in range(max(0, targets[rank] - len(schedules[rank])))
        ]
        transfers: list[list[tuple[int, int, int]]] = [[] for _ in range(num_shards)]
        recipient_index = 0
        for donor in range(num_shards):
            excess = len(schedules[donor]) - targets[donor]
            for _ in range(max(0, excess)):
                position = len(schedules[donor]) - 1
                source_index = schedules[donor][position]
                source_ordinal = schedules[donor][: position + 1].count(source_index) - 1
                schedules[donor].pop()
                recipient = recipients[recipient_index]
                recipient_index += 1
                transfers[recipient].append((source_index, donor, source_ordinal))
        if recipient_index != len(recipients):
            raise RuntimeError("Full-mixture tail rebalance donor/recipient mismatch")

        schedule = schedules[shard_index]
        transfer_schedule = transfers[shard_index]
        if len(schedule) + len(transfer_schedule) != targets[shard_index]:
            raise RuntimeError("Full-mixture tail rebalance produced the wrong shard size")
        yielded = 0
        for position, source_index in enumerate(schedule):
            row = next(iterators[source_index])
            if position < start_offset:
                continue
            yield row
            yielded += 1
            if limit is not None and yielded >= limit:
                return
        for transfer_index, (source_index, donor, source_ordinal) in enumerate(
            transfer_schedule, start=len(schedule)
        ):
            iterator = self.datasets[source_index].records(
                epoch=epoch,
                shard_index=donor,
                num_shards=num_shards,
                start_offset=source_ordinal,
                limit=1,
            )
            try:
                row = next(iterator)
            except StopIteration as error:
                raise RuntimeError(
                    "Full-mixture tail transfer is absent: "
                    f"source={source_index}, donor={donor}, ordinal={source_ordinal}"
                ) from error
            if transfer_index < start_offset:
                continue
            yield row
            yielded += 1
            if limit is not None and yielded >= limit:
                return


TrainingDataset = (
    RouteDataset
    | CompositeRouteDataset
    | CompositeExternalEditDataset
    | ParquetEditDataset
    | IndexedTarMultiImageDataset
    | ParquetMultiImageDataset
    | FullyShuffledCompositeDataset
)


def load_training_dataset(
    sources: tuple[DatasetSource, ...],
    route: str,
    external_sources: tuple[ExternalEditSource, ...] = (),
    external_multi_sources: tuple[ExternalMultiSource, ...] = (),
    external_parquet_multi_sources: tuple[ExternalParquetMultiSource, ...] = (),
    external_parquet_edit_sources: tuple[ExternalParquetEditSource, ...] = (),
) -> TrainingDataset:
    if (external_sources or external_parquet_edit_sources) and (
        external_multi_sources or external_parquet_multi_sources
    ):
        raise ValueError("Edit and multi-image external corpora cannot be mixed")
    if external_multi_sources or external_parquet_multi_sources:
        datasets: tuple[Any, ...] = (
            *(RouteDataset(source.dataset_dir, source.route) for source in sources),
            *(IndexedTarMultiImageDataset(source, route) for source in external_multi_sources),
            *(ParquetMultiImageDataset(source, route) for source in external_parquet_multi_sources),
        )
        if len(datasets) == 1:
            return datasets[0]
        return FullyShuffledCompositeDataset(datasets, route)
    if external_sources or external_parquet_edit_sources:
        if sources:
            raise ValueError("Frozen releases and external edit corpora cannot be mixed")
        datasets: tuple[Any, ...] = (
            *((CompositeExternalEditDataset(external_sources, route),) if external_sources else ()),
            *(ParquetEditDataset(source, route) for source in external_parquet_edit_sources),
        )
        if len(datasets) == 1:
            return datasets[0]
        return FullyShuffledCompositeDataset(datasets, route)
    if len(sources) == 1:
        source = sources[0]
        return RouteDataset(source.dataset_dir, source.route)
    return CompositeRouteDataset(sources, route)
