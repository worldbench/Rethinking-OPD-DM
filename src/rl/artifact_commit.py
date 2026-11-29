"""Transactional artifact watermarks for strict RL checkpoint resume.

Model/optimizer/RNG state is not enough for strict resume: append-only JSONL
evidence and monitor PNGs can be ahead of the most recent checkpoint.  This
module captures the committed artifact prefix and rolls an interrupted attempt
back to that prefix without silently discarding the uncommitted suffix.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _file_sha256(path: Path, *, limit: int | None = None) -> str:
    digest = hashlib.sha256()
    remaining = limit
    with path.open("rb") as handle:
        while remaining is None or remaining:
            size = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
            block = handle.read(size)
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    if remaining not in (None, 0):
        raise ValueError(f"artifact shorter than committed prefix: {path}")
    return digest.hexdigest()


def _regular_file(path: Path) -> os.stat_result:
    value = path.lstat()
    if not stat.S_ISREG(value.st_mode) or path.is_symlink() or value.st_nlink != 1:
        raise ValueError(f"artifact must be a regular non-symlink file: {path}")
    return value


def _relative_file(root: Path, value: str | Path) -> tuple[str, Path]:
    root = root.resolve()
    candidate = Path(value)
    path = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"artifact escapes output root: {value}") from error
    if relative in {"", "."}:
        raise ValueError("artifact path must name a file below the output root")
    return relative, path


def _jsonl_prefix(path: Path) -> tuple[int, str]:
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"committed JSONL has an incomplete final row: {path}")
    rows = 0
    for line in raw.splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise TypeError(f"committed JSONL row is not an object: {path}")
        rows += 1
    return rows, hashlib.sha256(raw).hexdigest()


def _validate_watermark(value: Mapping[str, int]) -> dict[str, int]:
    result = dict(value)
    if (
        set(result) < {"logical_completed", "physical_completed"}
        or any(type(item) is not int or item < 0 for item in result.values())
        or result["physical_completed"] < result["logical_completed"]
    ):
        raise ValueError("invalid RPC commit watermark")
    return dict(sorted(result.items()))


def _monitor_manifest(output: Path, monitor_root: str | Path) -> dict[str, Any]:
    relative_root, root = _relative_file(output, monitor_root)
    if root.exists() and (root.is_symlink() or not root.is_dir()):
        raise ValueError("monitor root must be a real directory when present")
    files = []
    if root.exists():
        for path in sorted(item for item in root.rglob("*") if item.suffix.lower() == ".png"):
            info = _regular_file(path)
            relative, _ = _relative_file(output, path)
            files.append(
                {"path": relative, "size_bytes": info.st_size, "sha256": _file_sha256(path)}
            )
    return {
        "root": relative_root,
        "files": files,
        "manifest_sha256": _canonical_sha256(files),
    }


def capture_artifact_commit(
    output_dir: str | Path,
    *,
    jsonl_paths: Iterable[str | Path],
    monitor_root: str | Path,
    rpc_watermark: Mapping[str, int],
    update: int,
    run_id: str,
    reward_cluster_contract_sha256: str,
) -> dict[str, Any]:
    """Capture complete JSONL prefixes and the exact committed monitor PNG set."""

    output = Path(output_dir).resolve()
    if not output.is_dir() or output.is_symlink():
        raise ValueError("artifact commit requires an existing real output directory")
    if type(update) is not int or update < 0 or not run_id:
        raise ValueError("artifact commit requires a nonnegative update and run ID")
    if (
        len(reward_cluster_contract_sha256) != 64
        or any(character not in "0123456789abcdef" for character in reward_cluster_contract_sha256)
    ):
        raise ValueError("artifact commit requires a lowercase cluster SHA-256")
    records: dict[str, dict[str, Any]] = {}
    for value in jsonl_paths:
        relative, path = _relative_file(output, value)
        if relative in records:
            raise ValueError(f"duplicate JSONL artifact: {relative}")
        if path.exists():
            info = _regular_file(path)
            rows, digest = _jsonl_prefix(path)
            records[relative] = {
                "exists": True,
                "offset": info.st_size,
                "rows": rows,
                "prefix_sha256": digest,
            }
        else:
            records[relative] = {
                "exists": False,
                "offset": 0,
                "rows": 0,
                "prefix_sha256": EMPTY_SHA256,
            }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "output_dir": str(output),
        "run_id": run_id,
        "update": update,
        "reward_cluster_contract_sha256": reward_cluster_contract_sha256,
        "rpc_watermark": _validate_watermark(rpc_watermark),
        "jsonl": dict(sorted(records.items())),
        "monitor_png": _monitor_manifest(output, monitor_root),
    }
    return {**payload, "commit_sha256": _canonical_sha256(payload)}


def validate_artifact_commit(commit: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a checkpoint-embedded commit without touching the filesystem."""

    value = dict(commit)
    digest = value.pop("commit_sha256", None)
    if value.get("schema_version") != SCHEMA_VERSION or digest != _canonical_sha256(value):
        raise ValueError("artifact commit schema/hash mismatch")
    if not isinstance(value.get("run_id"), str) or not value["run_id"]:
        raise ValueError("artifact commit run ID is invalid")
    if type(value.get("update")) is not int or value["update"] < 0:
        raise ValueError("artifact commit update is invalid")
    output_dir = value.get("output_dir")
    cluster_sha = value.get("reward_cluster_contract_sha256")
    if not isinstance(output_dir, str) or not Path(output_dir).is_absolute():
        raise ValueError("artifact commit output root is invalid")
    if (
        not isinstance(cluster_sha, str)
        or len(cluster_sha) != 64
        or any(character not in "0123456789abcdef" for character in cluster_sha)
    ):
        raise ValueError("artifact commit cluster SHA-256 is invalid")
    _validate_watermark(value.get("rpc_watermark") or {})
    records = value.get("jsonl")
    if not isinstance(records, dict):
        raise TypeError("artifact commit JSONL mapping is invalid")
    for relative, record in records.items():
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not isinstance(record, dict)
            or type(record.get("exists")) is not bool
            or type(record.get("offset")) is not int
            or record["offset"] < 0
            or type(record.get("rows")) is not int
            or record["rows"] < 0
            or not isinstance(record.get("prefix_sha256"), str)
            or len(record["prefix_sha256"]) != 64
            or (not record["exists"] and record != {
                "exists": False,
                "offset": 0,
                "rows": 0,
                "prefix_sha256": EMPTY_SHA256,
            })
        ):
            raise ValueError(f"invalid committed JSONL record: {relative}")
    monitor = value.get("monitor_png")
    if (
        not isinstance(monitor, dict)
        or not isinstance(monitor.get("root"), str)
        or not isinstance(monitor.get("files"), list)
        or monitor.get("manifest_sha256") != _canonical_sha256(monitor.get("files"))
    ):
        raise ValueError("artifact commit monitor manifest is invalid")
    root = Path(monitor["root"])
    if root.is_absolute() or ".." in root.parts or root.as_posix() in {"", "."}:
        raise ValueError("artifact commit monitor root is invalid")
    seen = set()
    for record in monitor["files"]:
        path = Path(record.get("path", "")) if isinstance(record, dict) else Path()
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("path"), str)
            or path.is_absolute()
            or ".." in path.parts
            or path.suffix.lower() != ".png"
            or path.as_posix() in seen
            or type(record.get("size_bytes")) is not int
            or record["size_bytes"] < 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
        ):
            raise ValueError("artifact commit monitor file record is invalid")
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError("artifact commit monitor file escapes monitor root") from error
        seen.add(path.as_posix())
    return {**value, "commit_sha256": digest}


def checkpoint_artifact_binding(commit: Mapping[str, Any]) -> dict[str, Any]:
    """Return the minimal immutable metadata fields stored beside checkpoint state."""

    value = validate_artifact_commit(commit)
    return {
        "artifact_commit_schema_version": value["schema_version"],
        "artifact_commit_sha256": value["commit_sha256"],
        "artifact_commit_update": value["update"],
        "artifact_commit_run_id": value["run_id"],
        "reward_cluster_contract_sha256": value["reward_cluster_contract_sha256"],
    }


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _archive_bytes(path: Path, payload: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return {
        "path": str(path),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def recover_artifacts_to_commit(
    output_dir: str | Path,
    commit: Mapping[str, Any],
    *,
    archive_dir: str | Path,
) -> dict[str, Any]:
    """Archive every uncommitted suffix, then restore the committed artifact view.

    All committed prefixes and PNGs are validated before any output mutation.  A
    recovery archive is fully fsynced and marked complete before truncation or
    deletion begins; any mismatch fails closed and leaves outputs untouched.
    """

    value = validate_artifact_commit(commit)
    output = Path(output_dir).resolve()
    archive = Path(archive_dir).resolve()
    if str(output) != value["output_dir"]:
        raise ValueError("resume output differs from checkpoint artifact root")
    if archive.exists() or archive.is_relative_to(output):
        raise ValueError("recovery archive must be fresh and outside the output root")

    jsonl_operations = []
    for relative, record in value["jsonl"].items():
        _, path = _relative_file(output, relative)
        if not path.exists():
            if record["exists"]:
                raise RuntimeError(f"committed JSONL disappeared: {relative}")
            jsonl_operations.append((relative, path, record, b""))
            continue
        info = _regular_file(path)
        if info.st_size < record["offset"]:
            raise RuntimeError(f"JSONL is shorter than checkpoint prefix: {relative}")
        if _file_sha256(path, limit=record["offset"]) != record["prefix_sha256"]:
            raise RuntimeError(f"committed JSONL prefix changed: {relative}")
        with path.open("rb") as handle:
            prefix = handle.read(record["offset"])
            suffix = handle.read()
        if prefix and not prefix.endswith(b"\n"):
            raise RuntimeError(f"committed JSONL prefix ends in a partial row: {relative}")
        if len(prefix.splitlines()) != record["rows"]:
            raise RuntimeError(f"committed JSONL row count changed: {relative}")
        jsonl_operations.append((relative, path, record, suffix))

    monitor = value["monitor_png"]
    _, monitor_root = _relative_file(output, monitor["root"])
    committed_png = {record["path"]: record for record in monitor["files"]}
    for relative, record in committed_png.items():
        _, path = _relative_file(output, relative)
        if not path.exists():
            raise RuntimeError(f"committed monitor PNG disappeared: {relative}")
        info = _regular_file(path)
        if info.st_size != record.get("size_bytes") or _file_sha256(path) != record.get("sha256"):
            raise RuntimeError(f"committed monitor PNG changed: {relative}")
    current_png: dict[str, Path] = {}
    if monitor_root.exists():
        if monitor_root.is_symlink() or not monitor_root.is_dir():
            raise RuntimeError("monitor PNG root changed type")
        for path in sorted(
            item for item in monitor_root.rglob("*") if item.suffix.lower() == ".png"
        ):
            _regular_file(path)
            relative, _ = _relative_file(output, path)
            current_png[relative] = path
    extra_png = {name: path for name, path in current_png.items() if name not in committed_png}

    archive.mkdir(parents=True)
    plan = {
        "schema_version": SCHEMA_VERSION,
        "commit_sha256": value["commit_sha256"],
        "output_dir": str(output),
        "jsonl": [
            {
                "path": relative,
                "committed_offset": record["offset"],
                "suffix_size_bytes": len(suffix),
                "suffix_sha256": hashlib.sha256(suffix).hexdigest(),
            }
            for relative, _path, record, suffix in jsonl_operations
        ],
        "extra_monitor_png": sorted(extra_png),
    }
    _atomic_json(archive / "RECOVERY_PLAN.json", plan)
    archived_jsonl = {}
    for relative, _path, _record, suffix in jsonl_operations:
        if suffix:
            archived_jsonl[relative] = _archive_bytes(
                archive / "jsonl" / (relative + ".suffix"), suffix
            )
    archived_png = {}
    for relative, path in extra_png.items():
        destination = archive / "monitor" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        with destination.open("rb") as handle:
            os.fsync(handle.fileno())
        archived_png[relative] = {
            "path": str(destination),
            "size_bytes": destination.stat().st_size,
            "sha256": _file_sha256(destination),
        }
    archived = {"jsonl_suffixes": archived_jsonl, "monitor_png": archived_png}
    _atomic_json(archive / "ARCHIVE_COMPLETE.json", archived)

    for _relative, path, record, suffix in jsonl_operations:
        if not path.exists() and not record["exists"]:
            continue
        if not record["exists"]:
            path.unlink()
        elif suffix:
            with path.open("r+b") as handle:
                handle.truncate(record["offset"])
                handle.flush()
                os.fsync(handle.fileno())
    for path in extra_png.values():
        path.unlink()

    for relative, path, record, _suffix in jsonl_operations:
        if record["exists"]:
            if (
                path.stat().st_size != record["offset"]
                or _file_sha256(path) != record["prefix_sha256"]
            ):
                raise RuntimeError(f"post-recovery JSONL verification failed: {relative}")
        elif path.exists():
            raise RuntimeError(f"post-recovery absent JSONL still exists: {relative}")
    if any(path.exists() for path in extra_png.values()):
        raise RuntimeError("post-recovery uncommitted monitor PNG remains")
    result = {
        "complete": True,
        "commit_sha256": value["commit_sha256"],
        "archive_dir": str(archive),
        "archived": archived,
    }
    _atomic_json(archive / "RECOVERY_COMPLETE.json", result)
    return result
