"""Download the Hub benchmark and its pinned evaluation metadata."""

from __future__ import annotations

import hashlib
import gzip
import io
import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data.manifest import file_sha256, write_jsonl

DEFAULT_REPO_ID = "WeiChow/Rethink-Bench"
DEFAULT_REVISION = "ed8c1f7b9c226e62094b8b2f4fddf3e661c396f6"
DEFAULT_METADATA_REVISION = "775652c25950bb4b8303e001aa75a91c40e00841"
METADATA_FILENAME = "benchmark_metadata.json.gz"
IMAGE_COLUMNS = ("target", *(f"input_{index}" for index in range(1, 11)))

BENCHMARK_SPLITS = (
    "T2I_GENERAL", "T2I_TEXT", "T2I_PORTRAIT", "T2I_DESIGN", "T2I_REALISM",
    "I2I_LOCAL", "I2I_GLOBAL", "I2I_TEXT", "I2I_HELDOUT",
    "MI2I_IDENTITY", "MI2I_COMPOSITION", "MI2I_SPATIAL", "MI2I_HELDOUT",
)

def resolve_benchmark_metadata(
    *, metadata_bundle: str | Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    metadata_revision: str = DEFAULT_METADATA_REVISION,
    cache_dir: str | Path | None = None,
) -> Path:
    """Use a local override or download the metadata from a fixed Hub commit."""
    if metadata_bundle is not None:
        return Path(metadata_bundle)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id=repo_id,
        filename=METADATA_FILENAME,
        repo_type="dataset",
        revision=metadata_revision,
        cache_dir=str(cache_dir) if cache_dir else None,
    ))


def load_benchmark_metadata(
    split: str, *, metadata_bundle: str | Path | None = None,
    repo_id: str = DEFAULT_REPO_ID, revision: str = DEFAULT_REVISION,
    metadata_revision: str = DEFAULT_METADATA_REVISION,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read sample IDs and judging rules bound to the published Hub revision."""
    split = split.upper().replace("-", "_")
    if split not in BENCHMARK_SPLITS:
        raise ValueError(f"Unknown benchmark split: {split}")
    path = resolve_benchmark_metadata(metadata_bundle=metadata_bundle, repo_id=repo_id,
                                      metadata_revision=metadata_revision, cache_dir=cache_dir)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported benchmark metadata schema")
    if payload.get("repo_id") != repo_id or payload.get("revision") != revision:
        raise ValueError("Benchmark metadata does not match the requested Hub repository/revision")
    splits = payload.get("splits")
    if not isinstance(splits, Mapping):
        raise ValueError("Benchmark metadata must contain a split mapping")
    rows = splits.get(split)
    if not isinstance(rows, list) or len(rows) != 100:
        raise ValueError(f"Expected 100 metadata rows for {split}")
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping) or not {"sample_id", "prompt", "input_mode", "judge"} <= row.keys():
            raise ValueError(f"Incomplete benchmark metadata for {split} idx={idx}")
        if (not isinstance(row["sample_id"], str) or not row["sample_id"]
                or not isinstance(row["prompt"], str) or not isinstance(row["judge"], Mapping)
                or row["input_mode"] not in ("t2i", "i2i", "mi2i")):
            raise ValueError(f"Invalid benchmark metadata for {split} idx={idx}")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate benchmark sample IDs for {split}")
    return rows


def prepare_hf_judge_view(
    *,
    split: str,
    output_root: str | Path,
    metadata_bundle: str | Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    metadata_revision: str = DEFAULT_METADATA_REVISION,
    cache_dir: str | Path | None = None,
    force: bool = False,
    dataset_loader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Materialize one Hub split and preserve its published judging metadata.

    The public Parquet intentionally contains only prompts and images. This adapter verifies its
    row order/content against the pinned Hub metadata, writes the embedded image bytes to disk,
    and rewrites image locators while retaining sample IDs, rubrics, and Q-Judger IDs.
    """

    split = split.upper().replace("-", "_")
    if split not in BENCHMARK_SPLITS:
        raise ValueError(f"Unknown benchmark split: {split}")
    source_metadata = resolve_benchmark_metadata(metadata_bundle=metadata_bundle, repo_id=repo_id,
                                                 metadata_revision=metadata_revision, cache_dir=cache_dir)
    manifest = load_benchmark_metadata(split, metadata_bundle=source_metadata,
                                       repo_id=repo_id, revision=revision)

    destination = Path(output_root) / split
    if destination.exists():
        if not force:
            raise FileExistsError(f"Judge view already exists: {destination}")
        shutil.rmtree(destination)
    assets = destination / "assets"
    assets.mkdir(parents=True)

    if dataset_loader is None:
        from datasets import Image, load_dataset

        dataset_loader = load_dataset
        dataset = dataset_loader(
            repo_id,
            "default",
            split=split,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        for column in IMAGE_COLUMNS:
            dataset = dataset.cast_column(column, Image(decode=False))
    else:
        dataset = dataset_loader(
            repo_id,
            "default",
            split=split,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
        )

    hub_rows = sorted((dict(row) for row in dataset), key=lambda row: int(row["idx"]))
    if len(hub_rows) != 100:
        raise ValueError(f"Expected 100 Hub rows for {split}, got {len(hub_rows)}")
    expected_columns = {"idx", "mode", "prompt", *IMAGE_COLUMNS}
    for row in hub_rows:
        if set(row) != expected_columns:
            raise ValueError(
                f"Unexpected Hub schema for {split}: "
                f"missing={sorted(expected_columns - set(row))}, "
                f"extra={sorted(set(row) - expected_columns)}"
            )
    if [int(row["idx"]) for row in hub_rows] != list(range(1, 101)):
        raise ValueError(f"Hub idx must be exactly 1..100 for {split}")

    materialized: list[dict[str, Any]] = []
    image_count = 0
    for idx, (sample_source, hub_row) in enumerate(zip(manifest, hub_rows), start=1):
        sample = dict(sample_source)
        expected_mode = str(sample.get("subtask") or sample.get("input_mode") or "")
        if str(hub_row["prompt"]) != str(sample["prompt"]):
            raise ValueError(f"Prompt mismatch for {split} idx={idx}")
        if str(hub_row["mode"]) != expected_mode:
            raise ValueError(f"Mode mismatch for {split} idx={idx}")

        expected_inputs = _input_locators(sample)
        actual_inputs = _contiguous_inputs(hub_row, split=split, idx=idx)
        if len(actual_inputs) != len(expected_inputs):
            raise ValueError(
                f"Input count mismatch for {split} idx={idx}: "
                f"Hub={len(actual_inputs)}, manifest={len(expected_inputs)}"
            )
        target_present = hub_row.get("target") is not None
        if target_present != bool(sample.get("target_image")):
            raise ValueError(f"Target presence mismatch for {split} idx={idx}")

        paths = [
            _write_image(value, assets=assets, idx=idx, role=f"input_{position}")
            for position, value in enumerate(actual_inputs, start=1)
        ]
        image_count += len(paths)
        if sample.get("source_image"):
            sample["source_image"] = str(paths[0].resolve())
            sample["reference_images"] = [str(path.resolve()) for path in paths[1:]]
        else:
            sample["reference_images"] = [str(path.resolve()) for path in paths]

        if target_present:
            target = _write_image(hub_row["target"], assets=assets, idx=idx, role="target")
            sample["target_image"] = str(target.resolve())
            image_count += 1
        else:
            sample["target_image"] = None
        materialized.append(sample)

    output_manifest = destination / "manifest.jsonl"
    write_jsonl(materialized, output_manifest)
    metadata = {
        "status": "pass",
        "repo_id": repo_id,
        "revision": revision,
        "metadata_revision": metadata_revision if metadata_bundle is None else None,
        "config": "default",
        "split": split,
        "rows": len(materialized),
        "images": image_count,
        "source_metadata": str(source_metadata),
        "source_metadata_sha256": file_sha256(source_metadata),
        "judge_manifest": str(output_manifest),
        "judge_manifest_sha256": file_sha256(output_manifest),
    }
    (destination / "validation.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def prepare_all_hf_judge_views(
    *,
    output_root: str | Path,
    metadata_bundle: str | Path | None = None,
    splits: Sequence[str] = (),
    **kwargs: Any,
) -> list[dict[str, Any]]:
    selected = [value.upper().replace("-", "_") for value in splits] or list(BENCHMARK_SPLITS)
    unknown = sorted(set(selected) - set(BENCHMARK_SPLITS))
    if unknown:
        raise ValueError(f"Unknown benchmark splits: {unknown}")
    return [
        prepare_hf_judge_view(
            split=split,
            metadata_bundle=metadata_bundle,
            output_root=output_root,
            **kwargs,
        )
        for split in selected
    ]


def _input_locators(sample: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    if sample.get("source_image"):
        values.append(str(sample["source_image"]))
    values.extend(str(value) for value in sample.get("reference_images", ()) if value)
    if len(values) > 10:
        raise ValueError(f"{sample['sample_id']} has more than 10 judge inputs")
    return values


def _contiguous_inputs(row: Mapping[str, Any], *, split: str, idx: int) -> list[Any]:
    values = [row.get(f"input_{position}") for position in range(1, 11)]
    present = [value for value in values if value is not None]
    if values[: len(present)] != present or any(values[len(present) :]):
        raise ValueError(f"Non-contiguous Hub inputs for {split} idx={idx}")
    return present


def _write_image(value: Any, *, assets: Path, idx: int, role: str) -> Path:
    payload = _image_bytes(value)
    extension = _verified_extension(payload)
    digest = hashlib.sha256(payload).hexdigest()
    path = assets / f"{idx:03d}_{role}_{digest[:16]}{extension}"
    path.write_bytes(payload)
    return path


def _image_bytes(value: Any) -> bytes:
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected Hugging Face Image mapping, got {type(value).__name__}")
    payload = value.get("bytes")
    if payload is not None:
        return bytes(payload)
    path = value.get("path")
    if not path:
        raise ValueError("Hugging Face Image has neither bytes nor path")
    return Path(str(path)).read_bytes()


def _verified_extension(payload: bytes) -> str:
    from PIL import Image as PILImage

    with PILImage.open(io.BytesIO(payload)) as image:
        image.verify()
        image_format = str(image.format or "").lower()
    extensions = {"jpeg": ".jpg", "png": ".png", "webp": ".webp", "gif": ".gif"}
    if image_format not in extensions:
        raise ValueError(f"Unsupported embedded image format: {image_format}")
    return extensions[image_format]
