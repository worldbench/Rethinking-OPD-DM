"""Lossless bridge to Qwen-Image-Bench's official batched ``judge.py``."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from eval.schema import JUDGE_RESULT_VERSION, validate_judge_result
from src.data.manifest import load_records, write_jsonl
from src.data.schema import stable_hash


def export_official_inputs(
    manifest: Iterable[Mapping[str, Any]],
    generations: Iterable[Mapping[str, Any]],
    output: str | Path,
) -> int:
    by_id = {str(record["sample_id"]): record for record in manifest}
    rows: list[dict[str, Any]] = []
    for generation in generations:
        sample = by_id.get(str(generation["sample_id"]))
        if sample is None or sample.get("judge", {}).get("backend") != "q_judger":
            continue
        bench_id = sample.get("metadata", {}).get("qwen_bench_id")
        if bench_id is None:
            raise ValueError(f"Missing qwen_bench_id for {sample['sample_id']}")
        rows.append(
            {
                "ID": int(bench_id),
                "prompt": sample["prompt"],
                "image_path": generation["image_path"],
                "request_id": stable_hash(
                    {
                        "sample_id": sample["sample_id"],
                        "system_id": generation["system_id"],
                        "generation_seed": generation["generation_seed"],
                        "image_sha256": generation["image_sha256"],
                    }
                ),
                "sample_id": sample["sample_id"],
                "route": sample["route"],
                "subtask": sample["subtask"],
                "system_id": generation["system_id"],
                "generation_seed": generation["generation_seed"],
            }
        )
    write_jsonl(rows, output)
    return len(rows)


def import_official_outputs(
    path: str | Path,
    output: str | Path,
    manifest: Iterable[Mapping[str, Any]],
) -> int:
    """Import only the route facets pre-registered in the frozen manifest."""

    manifest_by_id = {str(record["sample_id"]): record for record in manifest}
    results: list[dict[str, Any]] = []
    for row in load_records(path):
        payload = row.get("judge_model_output")
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, Mapping):
            raise TypeError("Official Q-Judger output lacks judge_model_output JSON")
        sample = manifest_by_id.get(str(row["sample_id"]))
        if sample is None:
            raise ValueError(f"Official Q-Judger output has unknown sample {row['sample_id']}")
        facets = sample.get("judge", {}).get("facets") or ()
        fallback_raw_outputs: dict[str, str] = {}
        scores = _registered_facet_scores(
            payload,
            facets,
            raw_outputs=row,
            used_raw_outputs=fallback_raw_outputs,
        )
        not_applicable = not scores
        result = {
            "judge_result_version": JUDGE_RESULT_VERSION,
            "request_id": row["request_id"],
            "sample_id": row["sample_id"],
            "route": row["route"],
            "subtask": row["subtask"],
            "system_id": row["system_id"],
            "generation_seed": int(row["generation_seed"]),
            "backend": "q_judger-official-v1",
            "model": "Qwen/Qwen-Image-Bench",
            "scores": scores,
            "overall": None if not_applicable else sum(scores.values()) / len(scores),
            "rationale": (
                "All frozen manifest facets were explicitly judged N/A; this row is excluded "
                "from score aggregation."
                if not_applicable
                else "Only frozen manifest facets are aggregated from official output."
            ),
            "raw_response_sha256": stable_hash(payload),
            "status": "not_applicable" if not_applicable else "ok",
        }
        if fallback_raw_outputs:
            result["fallback_raw_response_sha256"] = stable_hash(fallback_raw_outputs)
        validate_judge_result(result)
        results.append(result)
    write_jsonl(results, output)
    return len(results)


def _flatten_numeric_scores(value: Any, prefix: str = "") -> dict[str, float]:
    scores: dict[str, float] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = f"{prefix}/{key}" if prefix else str(key)
            scores.update(_flatten_numeric_scores(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if 0 <= numeric <= 10:
            scores[prefix] = numeric
    return scores


class _MissingRegisteredFacet(ValueError):
    """The combined official payload omitted a frozen manifest facet."""


_DIRECT_SCORE_PATTERN = re.compile(
    r'("(?:\\.|[^"\\])*")\s*:\s*\{\s*"score"\s*:\s*'
    r'("(?:\\.|[^"\\])*"|-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)',
    re.IGNORECASE,
)


def _unique_score_value(value: Any, *, facet: str) -> Any:
    """Read the official score key case-insensitively, but reject ambiguity."""

    if not isinstance(value, Mapping):
        raise TypeError(f"Official Q-Judger facet is not a score mapping: {facet!r}")
    candidates = [(key, child) for key, child in value.items() if str(key).casefold() == "score"]
    if not candidates:
        raise ValueError(f"Official Q-Judger facet lacks a score: {facet!r}")
    if len(candidates) != 1:
        raise ValueError(f"Official Q-Judger facet has ambiguous score keys: {facet!r}")
    return candidates[0][1]


def _registered_facet_scores(
    payload: Mapping[str, Any],
    facets: Iterable[str],
    *,
    raw_outputs: Mapping[str, Any] | None = None,
    used_raw_outputs: dict[str, str] | None = None,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for facet in facets:
        parts = [part.strip() for part in str(facet).split("/")]
        try:
            current, leaf = _resolve_facet_path(payload, parts, facet=str(facet))
            if (
                isinstance(current, Mapping)
                and "score" not in current
                and set(current) == {leaf}
            ):
                current = current[leaf]
            value = _unique_score_value(current, facet=str(facet))
        except _MissingRegisteredFacet:
            if raw_outputs is None:
                raise
            raw_key, raw_text, value = _resolve_raw_facet_score(raw_outputs, str(facet))
            if used_raw_outputs is not None:
                used_raw_outputs[raw_key] = raw_text
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric = float(value)
            if not 0 <= numeric <= 10:
                raise ValueError(f"Q-Judger facet {facet!r} is outside [0, 10]: {numeric}")
            scores[str(facet)] = numeric
    return scores


def _resolve_facet_path(
    current: Mapping[str, Any], parts: list[str], *, facet: str
) -> tuple[Any, str]:
    """Resolve all exact slash segmentations and reject semantic ambiguity."""

    candidates: list[tuple[Any, str]] = []

    def visit(value: Any, remaining: list[str], leaf: str) -> None:
        if not remaining:
            candidates.append((value, leaf))
            return
        if not isinstance(value, Mapping):
            return
        for key, child in value.items():
            key_parts = [part.strip() for part in str(key).split("/")]
            size = len(key_parts)
            if key_parts == remaining[:size]:
                visit(child, remaining[size:], str(key))

    visit(current, parts, parts[-1])
    if not candidates:
        raise _MissingRegisteredFacet(
            f"Official Q-Judger output is missing registered facet {facet!r}"
        )
    if len(candidates) != 1:
        raise ValueError(f"Official Q-Judger output has ambiguous registered facet {facet!r}")
    return candidates[0]


def _resolve_raw_facet_score(
    row: Mapping[str, Any], facet: str
) -> tuple[str, str, Any]:
    """Recover an explicitly emitted direct score from a malformed official dimension JSON.

    The official runner retains the raw response when its whole-object JSON parser fails. The
    frozen full facet path selects the dimension field and derives all possible leaf aliases;
    the longest matching alias wins, while ties are rejected rather than guessed.
    """

    parts = [part.strip() for part in facet.split("/")]
    dimension_key = _normalized_name(parts[0]) + "judgeoutput"
    raw_fields = [
        (str(key), value)
        for key, value in row.items()
        if _normalized_name(str(key)) == dimension_key and isinstance(value, str)
    ]
    if len(raw_fields) != 1:
        raise _MissingRegisteredFacet(
            f"Official Q-Judger output is missing registered facet {facet!r}"
        )
    raw_key, raw_text = raw_fields[0]
    scored_text = raw_text.rsplit("</think>", maxsplit=1)[-1]
    direct_scores: list[tuple[str, Any]] = []
    for match in _DIRECT_SCORE_PATTERN.finditer(scored_text):
        direct_scores.append((json.loads(match.group(1)), json.loads(match.group(2))))

    aliases = {
        _canonical_facet_name(" / ".join(parts[start:])): len(parts) - start
        for start in range(1, len(parts))
    }
    matches = [
        (aliases[_canonical_facet_name(key)], key, value)
        for key, value in direct_scores
        if _canonical_facet_name(key) in aliases
    ]
    if not matches:
        raise _MissingRegisteredFacet(
            f"Official Q-Judger output is missing registered facet {facet!r}"
        )
    longest = max(length for length, _, _ in matches)
    winners = [(key, value) for length, key, value in matches if length == longest]
    if len(winners) != 1:
        raise ValueError(f"Official Q-Judger raw output has ambiguous registered facet {facet!r}")
    return raw_key, raw_text, winners[0][1]


def _canonical_facet_name(value: str) -> str:
    return " / ".join(part.strip() for part in value.split("/"))


def _normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())
