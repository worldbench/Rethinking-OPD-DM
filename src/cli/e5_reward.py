"""Serve E5 reward adapters or freeze train-only normalization statistics."""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import yaml

from src.data.manifest import file_sha256
from src.rewards.adapters import build_reward_adapter
from src.rewards.normalization import fit_reward_normalization
from src.rewards.service import create_reward_app
from src.teacher.images import decode_release_image


def _mapping(path: str | Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError("reward config must be a mapping")
    return raw


def _resolve_normalization_source(spec: dict, rows: list[dict]) -> dict:
    """Bind an authored normalization contract to the scored train manifest."""

    resolved = dict(spec)
    manifests = {str(row.get("source_manifest", "")) for row in rows}
    digests = {str(row.get("source_manifest_sha256", "")) for row in rows}
    if len(manifests) != 1 or "" in manifests or len(digests) != 1 or "" in digests:
        raise ValueError("normalization score rows must share one source manifest binding")
    row_manifest = manifests.pop()
    row_digest = digests.pop()
    if resolved.get("source_manifest") == "AUTO_FROM_SCORES":
        resolved["source_manifest"] = row_manifest
    elif str(resolved.get("source_manifest")) != row_manifest:
        raise ValueError("normalization score manifest differs from its configured path")
    if resolved.get("source_manifest_sha256") == "AUTO_FROM_SCORES":
        resolved["source_manifest_sha256"] = row_digest
    elif str(resolved.get("source_manifest_sha256")) != row_digest:
        raise ValueError("normalization score manifest digest differs from its config")
    return resolved


def _normalization_row_binding(
    row: dict, *, component: str, manifest: Path, manifest_sha256: str
) -> dict:
    return {
        "split": "train",
        "route": str(row["route"]).upper(),
        "component": component,
        "sample_id": str(row["sample_id"]),
        "source_manifest": str(manifest),
        "source_manifest_sha256": manifest_sha256,
    }


def _score_normalization_manifest(
    *,
    adapter,
    component: str,
    manifest: Path,
    output: Path,
    expected_count: int,
    resume: bool,
    workers: int = 1,
) -> dict:
    if workers < 1:
        raise ValueError("normalization scoring workers must be positive")
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != expected_count:
        raise ValueError(
            f"normalization manifest requires exactly {expected_count} rows, got {len(rows)}"
        )
    if any(str(row.get("split", "")).lower() != "train" for row in rows):
        raise ValueError("normalization scoring accepts train rows only")
    sample_ids = [str(row.get("sample_id", "")) for row in rows]
    if not all(sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("normalization manifest sample IDs must be non-empty and unique")
    manifest = manifest.resolve()
    manifest_sha256 = file_sha256(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if output.exists():
        if not resume:
            raise FileExistsError(f"normalization score output already exists: {output}")
        existing = [
            json.loads(line)
            for line in output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if len(existing) > len(rows):
        raise ValueError("normalization score output is longer than its source manifest")
    for index, scored in enumerate(existing):
        expected = _normalization_row_binding(
            rows[index],
            component=component,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
        if any(scored.get(key) != value for key, value in expected.items()):
            raise ValueError("normalization score output is not an exact source-manifest prefix")
        if not math.isfinite(float(scored.get("raw_score", math.nan))):
            raise ValueError("normalization score output contains a non-finite reward")
    mode = "a" if output.exists() else "x"
    def score_row(row: dict) -> dict:
        candidate = decode_release_image(row["output_image"])
        conditions = (
            [decode_release_image(row["source_image"])]
            if row.get("source_image") is not None
            else []
        )
        try:
            raw_score = adapter.score(
                prompt=str(row["prompt"]),
                candidates=[candidate],
                condition_images=conditions,
            )[0]
        finally:
            candidate.close()
            for image in conditions:
                image.close()
        return {
            **_normalization_row_binding(
                row,
                component=component,
                manifest=manifest,
                manifest_sha256=manifest_sha256,
            ),
            "raw_score": raw_score,
        }

    remaining = rows[len(existing) :]
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    futures: list[Future] = []
    try:
        if executor is not None:
            futures = [executor.submit(score_row, row) for row in remaining]
        with output.open(mode, encoding="utf-8") as handle:
            scored_rows = (future.result() for future in futures) if executor else map(score_row, remaining)
            for scored in scored_rows:
                handle.write(json.dumps(scored, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    completion = {
        "version": 1,
        "status": "complete",
        "component": component,
        "split": "train",
        "rows": len(rows),
        "source_manifest": str(manifest),
        "source_manifest_sha256": manifest_sha256,
        "scores": str(output.resolve()),
        "scores_sha256": file_sha256(output),
        "workers": workers,
    }
    marker = output.with_name(output.name + ".complete.json")
    text = json.dumps(completion, indent=2, sort_keys=True) + "\n"
    if marker.exists() and marker.read_text(encoding="utf-8") != text:
        raise ValueError("normalization score completion marker changed")
    if not marker.exists():
        marker.write_text(text, encoding="utf-8")
    return completion


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--config", required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, required=True)
    fit = sub.add_parser("fit-normalization")
    fit.add_argument("--config", required=True)
    fit.add_argument("--scores", required=True)
    fit.add_argument("--output", required=True)
    score = sub.add_parser("score-normalization")
    score.add_argument("--service-config", required=True)
    score.add_argument("--component", required=True)
    score.add_argument("--manifest", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--expected-count", type=int, default=10_000)
    score.add_argument("--resume", action="store_true")
    score.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn

        config = _mapping(args.config)
        uvicorn.run(create_reward_app(config["components"]), host=args.host, port=args.port)
        return
    if args.command == "score-normalization":
        service = _mapping(args.service_config)
        component = str(args.component)
        adapter = build_reward_adapter(service["components"][component])
        completion = _score_normalization_manifest(
            adapter=adapter,
            component=component,
            manifest=Path(args.manifest),
            output=Path(args.output),
            expected_count=args.expected_count,
            resume=args.resume,
            workers=args.workers,
        )
        print(json.dumps(completion, sort_keys=True))
        return
    config = _mapping(args.config)
    rows = [json.loads(line) for line in Path(args.scores).read_text(encoding="utf-8").splitlines()]
    spec = _resolve_normalization_source(config["normalization"], rows)
    normalization = fit_reward_normalization(rows, **spec)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(normalization.to_dict(), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
