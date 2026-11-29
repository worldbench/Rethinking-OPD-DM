"""Prompt-only view of an immutable T2I train release for Judge-RL."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from src.teacher.config import SEED
from src.teacher.data import COLUMNS, RouteDataset

ADAPTER_NAME = "train_release_prompt_only_v1"
PROMPT_ONLY_COLUMNS = tuple(name for name in COLUMNS if name != "target_image")


def _order_key(*parts: object) -> str:
    return hashlib.sha256(":".join(str(part) for part in parts).encode()).hexdigest()


class T2IConditionPool:
    """Read the teacher's exact epoch-0 order without loading target image bytes."""

    def __init__(self, dataset_dir: str | Path, route: str):
        if not route.startswith("T2I-"):
            raise ValueError("prompt-only RL condition pools are restricted to T2I routes")
        self.dataset = RouteDataset(dataset_dir, route)
        self.route = route
        self.release = self.dataset.release

    def records(self, *, limit: int, epoch: int = 0) -> Iterator[dict[str, Any]]:
        if type(limit) is not int or not 0 < limit <= self.release.rows:
            raise ValueError("T2I condition pool limit must fit the frozen train release")
        from src.data.public_hf import PublicRouteDataset
        if isinstance(self.dataset, PublicRouteDataset):
            yield from self.dataset.records(epoch=epoch, limit=limit, columns=PROMPT_ONLY_COLUMNS)
            return
        import pyarrow.parquet as pq

        yielded = 0
        files = sorted(
            self.dataset.files,
            key=lambda path: _order_key(SEED, "epoch", epoch, path.name),
        )
        for file in files:
            parquet = pq.ParquetFile(file)
            row_groups = sorted(
                range(parquet.num_row_groups),
                key=lambda index: _order_key(SEED, "epoch", epoch, file.name, index),
            )
            for row_group in row_groups:
                table = parquet.read_row_group(row_group, columns=list(PROMPT_ONLY_COLUMNS))
                rows = table.to_pylist()
                rows.sort(
                    key=lambda row: _order_key(
                        SEED, "epoch", epoch, row["sample_id"]
                    )
                )
                for row in rows:
                    sample_id = str(row["sample_id"])
                    if row.get("route") != self.route:
                        raise ValueError(f"T2I pool route mismatch for {sample_id}")
                    if row.get("split") != "train" or row.get("input_mode") != "t2i":
                        raise ValueError(f"T2I pool contains a non-train/non-T2I row: {sample_id}")
                    if str(row.get("release_id")) != self.release.release_id:
                        raise ValueError(f"T2I pool release mismatch for {sample_id}")
                    if row.get("source_image") is not None or row.get("reference_images"):
                        raise ValueError(f"T2I pool row contains edit conditions: {sample_id}")
                    normalized = dict(row)
                    normalized["target_image"] = None
                    normalized["_rl_condition_pool_adapter"] = ADAPTER_NAME
                    yield normalized
                    yielded += 1
                    if yielded == limit:
                        return
        raise ValueError(f"T2I release ended after {yielded} rows; expected {limit}")


def load_t2i_condition_pool(
    dataset_dir: str | Path, route: str, *, limit: int
) -> tuple[RouteDataset, list[dict[str, Any]]]:
    pool = T2IConditionPool(dataset_dir, route)
    return pool.dataset, list(pool.records(limit=limit, epoch=0))
