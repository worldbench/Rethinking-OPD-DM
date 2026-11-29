"""Bounded-memory views of the published Rethink training Parquet files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator, Any

TRAIN_REPO = "WeiChow/Rethink-Train"
TRAIN_REVISION = "41517ef23af2f0ce8ec8bc30baec476af2efc0f1"
ROUTES = (
    "T2I-GENERAL", "T2I-TEXT", "T2I-PORTRAIT", "T2I-DESIGN", "T2I-REALISM",
    "I2I-LOCAL", "I2I-GLOBAL", "I2I-TEXT", "MI2I-IDENTITY",
    "MI2I-COMPOSITION", "MI2I-SPATIAL",
)
IMAGE_INPUTS = tuple(f"input_{i}" for i in range(1, 15))


def prepare_training_data(output_root: str | Path, *, source_dir: str | Path | None = None,
                          repo_id: str = TRAIN_REPO, revision: str = TRAIN_REVISION,
                          routes: tuple[str, ...] = ROUTES) -> dict[str, Any]:
    """Create small route descriptors; image bytes stay in the original Parquet/cache."""
    import pyarrow.parquet as pq
    output_root = Path(output_root).expanduser().resolve()
    unknown = set(routes) - set(ROUTES)
    if unknown:
        raise ValueError(f"Unknown training routes: {sorted(unknown)}")
    paths = {}
    for route in routes:
        name = f"{route}.parquet"
        if source_dir is None:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset",
                                       filename=name, revision=revision))
        else:
            path = Path(source_dir).expanduser().resolve() / name
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != 3000:
            raise ValueError(f"{name} must contain 3000 rows")
        required = {"idx", "mode", "prompt", "target", *IMAGE_INPUTS}
        if set(parquet.schema_arrow.names) != required:
            raise ValueError(f"Unexpected published schema: {name}")
        indices = parquet.read(columns=["idx"]).column("idx").to_pylist()
        if indices != list(range(1, 3001)):
            raise ValueError(f"{name}: idx must be ordered 1..3000")
        paths[route] = path.resolve()
    specs = {route: [(route, 1, 3000)] for route in routes}
    if {"I2I-GLOBAL", "I2I-LOCAL"} <= paths.keys():
        specs["I2I-GENERAL"] = [("I2I-GLOBAL", 1, 1500), ("I2I-LOCAL", 1, 1500)]
    outputs = {}
    for route, selections in specs.items():
        descriptor = {
            "format": "rethink-public-parquet-v1", "route": route,
            "repo_id": repo_id, "revision": revision, "seed": 2026, "rows": 3000,
            "ordering": "published idx order; composite selections concatenated",
            "files": [{"path": str(paths[name]), "route": name,
                       "first_idx": first, "last_idx": last,
                       "bytes": paths[name].stat().st_size} for name, first, last in selections],
        }
        destination = output_root / route.lower() / "PUBLIC_DATASET.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(descriptor, indent=2, sort_keys=True) + "\n"
        if destination.exists() and destination.read_text() != payload:
            raise FileExistsError(f"A different dataset descriptor already exists: {destination}")
        destination.write_text(payload)
        outputs[route] = str(destination.parent)
    return {"repo_id": repo_id, "revision": revision, "routes": outputs}


class PublicRouteDataset:
    """Stream row groups without extracting or copying embedded training images.

    Position-based rank sharding and resume offsets refer to the same published
    ordering in every epoch. This ordering is independent of the unreleased full
    Teacher training pools. All 14 reference columns are retained.
    """
    def __init__(self, dataset_dir: str | Path, route: str, *, expected_rows: int | None = None):
        import pyarrow.parquet as pq
        from src.teacher.data import TrainRelease
        self.dataset_dir = Path(dataset_dir)
        self.route = route
        descriptor = self.dataset_dir / "PUBLIC_DATASET.json"
        payload = descriptor.read_bytes()
        self.spec = json.loads(payload)
        if (self.spec.get("format") != "rethink-public-parquet-v1"
                or self.spec.get("route") != route or self.spec.get("seed") != 2026):
            raise ValueError("Invalid public route descriptor")
        selections = self.spec.get("files")
        if not isinstance(selections, list) or not selections:
            raise ValueError("Public route descriptor has no files")
        self.files = tuple(Path(x["path"]) for x in selections)
        count = 0
        for binding, path in zip(selections, self.files):
            if not path.is_file() or path.stat().st_size != binding["bytes"]:
                raise ValueError(f"Public Parquet size differs from its binding: {path}")
            rows = pq.ParquetFile(path).metadata.num_rows
            if not 1 <= binding["first_idx"] <= binding["last_idx"] <= rows:
                raise ValueError(f"Invalid row selection for {path}")
            count += binding["last_idx"] - binding["first_idx"] + 1
        if count != self.spec.get("rows") or (expected_rows is not None and count != expected_rows):
            raise ValueError("Public route row count mismatch")
        # Native resume metadata binds the descriptor and its source revision;
        # it does not pretend to be the original 100k release's image digest.
        digest = hashlib.sha256(payload).hexdigest()
        source = hashlib.sha256(json.dumps({k: self.spec[k] for k in
            ("repo_id", "revision", "files", "rows", "route")}, sort_keys=True).encode()).hexdigest()
        self.release = TrainRelease(route=route, release_id=f"{self.spec['repo_id']}@{self.spec['revision']}:{route}",
            rows=count, seed=2026, shards=len(self.files), content_root_sha256=source,
            manifest_sha256=digest, release_json_sha256=digest, sha256sums_sha256=source)

    def records(self, *, epoch: int = 0, limit: int | None = None, start_offset: int = 0,
                shard_index: int = 0, num_shards: int = 1, columns=None,
                require_all_columns: bool = False) -> Iterator[dict[str, Any]]:
        import pyarrow.parquet as pq
        from src.teacher.data import COLUMNS
        if epoch < 0 or start_offset < 0 or num_shards < 1 or not 0 <= shard_index < num_shards:
            raise ValueError("Invalid epoch/shard/offset")
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return
        requested = set(COLUMNS if columns is None else columns)
        raw_columns = ["idx", "mode", "prompt"]
        if {"source_image", "reference_images"} & requested:
            raw_columns += list(IMAGE_INPUTS)
        if "target_image" in requested:
            raw_columns.append("target")
        file_offset = yielded = 0
        for binding, file in zip(self.spec["files"], self.files):
            parquet = pq.ParquetFile(file)
            # Published files have one sample per row group. Iterate in small
            # batches as well so the adapter also works with regrouped Parquet.
            groups = None
            if parquet.num_row_groups == parquet.metadata.num_rows and all(
                    parquet.metadata.row_group(i).num_rows == 1 for i in range(parquet.num_row_groups)):
                groups = [i for i in range(binding["first_idx"] - 1, binding["last_idx"])
                          if (file_offset + i + 1 - binding["first_idx"]) % num_shards == shard_index
                          and (file_offset + i + 1 - binding["first_idx"]) // num_shards >= start_offset]
                if limit is not None:
                    groups = groups[:max(0, limit - yielded)]
            for batch in parquet.iter_batches(batch_size=8, columns=raw_columns, row_groups=groups):
                for raw in batch.to_pylist():
                    idx = int(raw["idx"])
                    if not binding["first_idx"] <= idx <= binding["last_idx"]:
                        continue
                    position = file_offset + idx - binding["first_idx"]
                    if position % num_shards != shard_index or position // num_shards < start_offset:
                        continue
                    mode = self.route.split("-", 1)[0].lower()
                    inputs = [raw.get(k) for k in IMAGE_INPUTS]
                    last = max((i for i, value in enumerate(inputs) if value is not None), default=-1)
                    if any(value is None for value in inputs[:last + 1]):
                        raise ValueError(f"Non-contiguous references: {binding['route']}:{idx}")
                    inputs = inputs[:last + 1]
                    row = {
                        "sample_id": f"rethink-train:{binding['route']}:{idx}",
                        "route": self.route, "split": "train", "input_mode": mode,
                        "prompt": str(raw["prompt"]), "subtask": str(raw["mode"]),
                        "source_image": inputs[0] if mode == "i2i" and inputs else None,
                        "reference_images": inputs if mode == "mi2i" else [],
                        "reference_roles": ["reference"] * len(inputs) if mode == "mi2i" else [],
                        "target_image": raw.get("target"), "dataset": self.spec["repo_id"],
                        "row_sha256": hashlib.sha256(f"{self.release.release_id}:{binding['route']}:{idx}".encode()).hexdigest(),
                        "source_dataset": self.spec["repo_id"], "release_id": self.release.release_id,
                    }
                    yield {key: row[key] for key in requested if key in row}
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
            file_offset += binding["last_idx"] - binding["first_idx"] + 1
