"""Resumable, deterministic judge execution over frozen generation artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from eval.assets import AssetResolver
from eval.judgers.base import JudgeBackend, JudgeRequest
from eval.schema import (
    JUDGE_RESULT_VERSION,
    judge_request_id,
    validate_judge_result,
)
from src.data.manifest import file_sha256, load_records
from src.data.schema import stable_hash

RUBRICS_PATH = Path(__file__).with_name("rubrics.yaml")


def load_rubrics(path: str | Path = RUBRICS_PATH) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or "rubrics" not in value:
        raise ValueError(f"Invalid rubric file: {path}")
    return value


def run_judging(
    manifest: Iterable[Mapping[str, Any]],
    generations: Iterable[Mapping[str, Any]],
    *,
    backend: JudgeBackend,
    resolver: AssetResolver,
    output: str | Path,
    pair_order_seed: int = 2026,
    max_retries: int = 3,
    allow_mock: bool = False,
    allow_backend_override: bool = False,
    workers: int = 1,
    failure_log: str | Path | None = None,
    first_success_gate: bool = False,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("workers must be positive")
    if max_retries < 1:
        raise ValueError("max_retries must be positive")
    started_at = datetime.now(timezone.utc).isoformat()
    manifest_by_id = {str(record["sample_id"]): dict(record) for record in manifest}
    tasks: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for generation_source in generations:
        generation = dict(generation_source)
        sample = manifest_by_id.get(str(generation["sample_id"]))
        if sample is None:
            raise ValueError(f"Generation references unknown sample {generation['sample_id']}")
        expected = str(sample.get("judge", {}).get("backend", ""))
        is_mock = backend.backend_id.startswith("mock")
        if is_mock and not allow_mock:
            raise ValueError("Mock judge requires explicit allow_mock=True")
        if not is_mock and expected == "q_judger" and not allow_backend_override:
            raise ValueError("Use the official Q-Judger export/import bridge for T2I records")
        request_id = judge_request_id(
            sample, generation, f"{backend.backend_id}:{backend.model}"
        )
        order = hashlib.sha256(f"{pair_order_seed}:{request_id}".encode()).hexdigest()
        tasks.append((order, sample, generation))
    tasks.sort(key=lambda item: item[0])

    destination = Path(output)
    completed: set[str] = set()
    if destination.exists():
        for result in load_records(destination):
            validate_judge_result(result)
            completed.add(str(result["request_id"]))
    rubrics = load_rubrics()
    written = 0
    failures: list[dict[str, Any]] = []
    gate_status = "not_requested"
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = [
        (sample, generation)
        for _, sample, generation in tasks
        if judge_request_id(
            sample, generation, f"{backend.backend_id}:{backend.model}"
        )
        not in completed
    ]

    def judge_one(sample: dict[str, Any], generation: dict[str, Any]) -> dict[str, Any]:
        request_id = judge_request_id(
            sample, generation, f"{backend.backend_id}:{backend.model}"
        )
        request = _build_request(sample, generation, request_id, resolver, rubrics)
        def attempt_failure(attempt: int, error: Exception) -> None:
            record_failure({
                "stage": "attempt",
                "request_id": request_id,
                "sample_id": sample["sample_id"],
                "route": sample["route"],
                "subtask": sample["subtask"],
                "system_id": generation["system_id"],
                "generation_seed": int(generation["generation_seed"]),
                "attempt": attempt,
                "max_retries": max_retries,
                "error_type": type(error).__name__,
                "error": str(error),
                "at_utc": datetime.now(timezone.utc).isoformat(),
            })

        response = _with_retries(
            backend, request, max_retries=max_retries, on_failure=attempt_failure,
        )
        result = {
            "judge_result_version": JUDGE_RESULT_VERSION,
            "request_id": request_id,
            "sample_id": sample["sample_id"],
            "route": sample["route"],
            "subtask": sample["subtask"],
            "system_id": generation["system_id"],
            "generation_seed": int(generation["generation_seed"]),
            "backend": backend.backend_id,
            "model": backend.model,
            "rubric_id": sample.get("judge", {}).get("rubric_id")
            or f"facets:{stable_hash(list(request.criteria))[:12]}",
            "criteria": list(request.criteria),
            "scores": response["scores"],
            "overall": float(response["overall"]),
            "rationale": response.get("rationale", ""),
            "ignored_score_keys": list(response.get("ignored_score_keys") or ()),
            "raw_response_sha256": stable_hash(response.get("raw_response")),
            "usage": response.get("usage"),
            "image_sha256": generation["image_sha256"],
            "manifest_sha256": generation["manifest_sha256"],
            "checkpoint_sha256": generation["checkpoint_sha256"],
            "config_sha256": generation["config_sha256"],
            "generation_code_sha256": generation["generation_code_sha256"],
            "prompt_sha256": stable_hash(sample["prompt"]),
            "judged_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "ok",
        }
        validate_judge_result(result)
        return result

    failure_path = Path(failure_log) if failure_log is not None else None
    if failure_path is not None and failure_path.resolve() == destination.resolve():
        raise ValueError("failure log must differ from judge results")
    failure_lock = threading.Lock()

    with ExitStack() as stack:
        failure_handle = None
        if failure_path is not None:
            failure_path.parent.mkdir(parents=True, exist_ok=True)
            failure_handle = stack.enter_context(failure_path.open("x", encoding="utf-8"))
        handle = stack.enter_context(destination.open("a", encoding="utf-8"))
        def record_failure(value: dict[str, Any]) -> None:
            if failure_handle is None:
                return
            with failure_lock:
                failure_handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
                failure_handle.flush()
                os.fsync(failure_handle.fileno())

        def terminal_failure(
            sample: dict[str, Any], generation: dict[str, Any], error: Exception
        ) -> dict[str, Any]:
            failure = {
                "request_id": judge_request_id(
                    sample, generation, f"{backend.backend_id}:{backend.model}"
                ),
                "sample_id": sample["sample_id"],
                "route": sample["route"],
                "subtask": sample["subtask"],
                "system_id": generation["system_id"],
                "generation_seed": int(generation["generation_seed"]),
                "error_type": type(error).__name__,
                "error": str(error),
            }
            failures.append(failure)
            record_failure({"stage": "terminal", **failure})
            return failure

        if first_success_gate:
            if completed:
                gate_status = "already_satisfied"
            elif pending:
                gate_sample, gate_generation = pending.pop(0)
                try:
                    gate_result = judge_one(gate_sample, gate_generation)
                except Exception as error:  # noqa: BLE001 - audited backend boundary.
                    terminal_failure(gate_sample, gate_generation, error)
                    gate_status = "failed"
                    pending.clear()
                else:
                    handle.write(
                        json.dumps(gate_result, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                    written += 1
                    gate_status = "passed"

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        future_tasks = {
            pool.submit(judge_one, sample, generation): (sample, generation)
            for sample, generation in pending
        }
        for future in as_completed(future_tasks):
            sample, generation = future_tasks[future]
            try:
                result = future.result()
                handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                written += 1
            except Exception as exc:  # noqa: BLE001 - resumable backend boundary
                terminal_failure(sample, generation, exc)
    if destination.exists():
        ordered = sorted(load_records(destination), key=lambda item: str(item["request_id"]))
        partial = destination.with_suffix(destination.suffix + ".partial")
        with partial.open("w", encoding="utf-8") as handle:
            for result in ordered:
                handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
        partial.replace(destination)
    metadata = {
        "judge_run_schema_version": 2,
        "backend": backend.backend_id,
        "model": backend.model,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "pair_order_seed": pair_order_seed,
        "allow_backend_override": allow_backend_override,
        "workers": workers,
        "first_success_gate": first_success_gate,
        "first_success_gate_status": gate_status,
        "requested": len(tasks),
        "already_completed": len(completed),
        "written": written,
        "failures": failures,
        "result_file_sha256": file_sha256(destination) if destination.exists() else None,
        "rubrics_sha256": file_sha256(RUBRICS_PATH),
    }
    destination.with_suffix(destination.suffix + ".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def _build_request(
    sample: Mapping[str, Any],
    generation: Mapping[str, Any],
    request_id: str,
    resolver: AssetResolver,
    rubrics: Mapping[str, Any],
) -> JudgeRequest:
    judge = sample.get("judge", {})
    rubric_id = judge.get("rubric_id")
    criteria = tuple(judge.get("facets") or ())
    if rubric_id:
        rubric = rubrics["rubrics"].get(rubric_id)
        if rubric is None:
            raise ValueError(f"Unknown rubric_id: {rubric_id}")
        criteria = tuple(rubric["criteria"])
    if not criteria:
        raise ValueError(f"No judge criteria for {sample['sample_id']}")
    return JudgeRequest(
        request_id=request_id,
        prompt=str(sample["prompt"]),
        candidate_image=resolver.resolve(str(generation["image_path"])),
        criteria=criteria,
        source_image=resolver.resolve(sample.get("source_image")),
        reference_images=tuple(
            resolver.resolve(value) for value in sample.get("reference_images", ())
        ),
        reference_roles=tuple(str(value) for value in sample.get("reference_roles", ())),
        metadata={"route": sample["route"], "subtask": sample["subtask"]},
    )


def _with_retries(
    backend: JudgeBackend, request: JudgeRequest, *, max_retries: int,
    on_failure: Callable[[int, Exception], None] | None = None,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            return backend.score(request)
        except Exception as exc:  # noqa: BLE001 - judge SDKs expose heterogeneous errors
            last_error = exc
            if on_failure is not None:
                on_failure(attempt + 1, exc)
            if attempt + 1 < max_retries:
                time.sleep(2**attempt)
    assert last_error is not None
    raise last_error
