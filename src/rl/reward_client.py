"""Idempotent client/cache protocol for the InternVL holistic reward service."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
GROUP_SCHEMA_VERSION = 2
GROUP_SIZE = 6
MAX_GROUP_IMAGES = 12
REWARD_AXES = (
    "instruction_following",
    "condition_fidelity",
    "preservation",
    "visual_quality",
)
REWARD_AXIS_WEIGHTS = {
    "instruction_following": 0.35,
    "condition_fidelity": 0.25,
    "preservation": 0.25,
    "visual_quality": 0.15,
}


def calibrated_axis_reward(axes: dict[str, Any]) -> float:
    """Deterministic v3 reward derived from the four audited edit axes."""

    if not isinstance(axes, dict) or set(axes) != set(REWARD_AXES):
        raise ValueError(f"audit axes must be exactly {REWARD_AXES}")
    values = {name: float(axes[name]) for name in REWARD_AXES}
    if any(not 0 <= value <= 100 for value in values.values()):
        raise ValueError("audit axis scores must lie in [0, 100]")
    return round(
        sum(REWARD_AXIS_WEIGHTS[name] * values[name] for name in REWARD_AXES),
        3,
    )


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def reward_request_hash(request: dict[str, Any]) -> str:
    required = ("schema_version", "route", "rubric_version", "instruction", "images")
    if any(key not in request for key in required):
        raise ValueError("reward request is missing immutable hash fields")
    images = request["images"]
    if not isinstance(images, list) or not images:
        raise ValueError("ordered images are required")
    if any("sha256" not in image or "role" not in image for image in images):
        raise ValueError("each ordered image requires role and sha256")
    return hashlib.sha256(_canonical(request)).hexdigest()


def _sha256_value(value: Any, *, label: str) -> str:
    digest = str(value)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return digest


def candidate_order_sha256(candidates: Any) -> str:
    if not isinstance(candidates, list) or len(candidates) != GROUP_SIZE:
        raise ValueError(f"reward group requires exactly {GROUP_SIZE} candidates")
    ordered = []
    for index, candidate in enumerate(candidates):
        if (
            not isinstance(candidate, dict)
            or set(candidate) != {"index", "sha256"}
            or candidate.get("index") != index
        ):
            raise ValueError("reward candidates must have ordered indices 0..5")
        ordered.append(
            {
                "index": index,
                "sha256": _sha256_value(
                    candidate.get("sha256"), label=f"candidate {index} sha256"
                ),
            }
        )
    return hashlib.sha256(_canonical(ordered)).hexdigest()


def reward_group_request_hash(request: dict[str, Any]) -> str:
    required = (
        "schema_version",
        "route",
        "rubric_version",
        "instruction",
        "images",
        "candidates",
        "candidate_order_sha256",
    )
    if set(request) != set(required):
        raise ValueError("reward group request fields do not match the strict schema")
    if int(request["schema_version"]) != GROUP_SCHEMA_VERSION:
        raise ValueError(f"reward group schema_version must be {GROUP_SCHEMA_VERSION}")
    images = request["images"]
    if not isinstance(images, list) or not 2 <= len(images) <= MAX_GROUP_IMAGES:
        raise ValueError(f"reward group must contain 2..{MAX_GROUP_IMAGES} ordered images")
    for image in images:
        if not isinstance(image, dict) or not str(image.get("role") or ""):
            raise ValueError("each ordered reward-group image requires a role")
        _sha256_value(image.get("sha256"), label="reward-group image sha256")
    if (
        images[-1]["role"] != "candidate_grid"
        or sum(image["role"] == "candidate_grid" for image in images) != 1
    ):
        raise ValueError("candidate_grid must be the final ordered reward-group image")
    order_hash = candidate_order_sha256(request["candidates"])
    if request["candidate_order_sha256"] != order_hash:
        raise ValueError("candidate_order_sha256 does not match ordered candidates")
    return hashlib.sha256(_canonical(request)).hexdigest()


def validate_reward_response(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("reward response must be an object")
    reward = float(value.get("reward", -1))
    if not 0 <= reward <= 100:
        raise ValueError("holistic reward must be in [0, 100]")
    axes = value.get("axes")
    expected_reward = calibrated_axis_reward(axes)
    if abs(reward - expected_reward) > 1.0e-6:
        raise ValueError(
            f"reward {reward} does not match deterministic axis reward {expected_reward}"
        )
    if not isinstance(value.get("reason"), str) or not value["reason"].strip():
        raise ValueError("audit reason is required")
    violations = value.get("violations")
    if not isinstance(violations, list):
        raise TypeError("violations must be a list")
    return {**value, "reward": reward}


def validate_raw_holistic_response(value: Any) -> dict[str, Any]:
    """Validate v4 raw holistic reward; axes are diagnostics, never a formula."""

    if not isinstance(value, dict):
        raise TypeError("raw holistic reward response must be an object")
    reward = float(value.get("reward", -1))
    if not 0 <= reward <= 100:
        raise ValueError("raw holistic reward must be in [0, 100]")
    axes = value.get("axes")
    if not isinstance(axes, dict) or set(axes) != set(REWARD_AXES):
        raise ValueError(f"audit axes must be exactly {REWARD_AXES}")
    if any(not 0 <= float(axes[name]) <= 100 for name in REWARD_AXES):
        raise ValueError("audit axis scores must lie in [0, 100]")
    if not isinstance(value.get("reason"), str) or not value["reason"].strip():
        raise ValueError("candidate comparison reason is required")
    if not isinstance(value.get("violations"), list):
        raise TypeError("violations must be a list")
    return {**value, "reward": reward}


def validate_reward_group_response(
    value: Any, request: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("reward group response must be an object")
    expected_fields = {
        "schema_version",
        "request_hash",
        "candidate_order_sha256",
        "candidate_hashes",
        "candidates",
        "comparison_summary",
        "tie_analysis",
    }
    if set(value) != expected_fields:
        raise ValueError("reward group response fields do not match the strict schema")
    request_hash = reward_group_request_hash(request)
    expected_order_hash = candidate_order_sha256(request["candidates"])
    if int(value.get("schema_version", -1)) != GROUP_SCHEMA_VERSION:
        raise ValueError("reward group response schema_version mismatch")
    if value.get("request_hash") != request_hash:
        raise ValueError("reward group response request_hash mismatch")
    if value.get("candidate_order_sha256") != expected_order_hash:
        raise ValueError("reward group response candidate order hash mismatch")
    expected_hashes = [candidate["sha256"] for candidate in request["candidates"]]
    if value.get("candidate_hashes") != expected_hashes:
        raise ValueError("reward group response candidate hashes/order mismatch")
    for field in ("comparison_summary", "tie_analysis"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ValueError(f"reward group {field} is required")
    candidates = value.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != GROUP_SIZE:
        raise ValueError(f"reward group response requires {GROUP_SIZE} candidates")
    normalized = []
    for index, (candidate, expected_hash) in enumerate(
        zip(candidates, expected_hashes, strict=True)
    ):
        if not isinstance(candidate, dict):
            raise TypeError("reward group candidate response must be an object")
        if set(candidate) != {
            "index",
            "sha256",
            "reward",
            "axes",
            "reason",
            "violations",
        }:
            raise ValueError("reward group candidate fields do not match the strict schema")
        if candidate.get("index") != index or candidate.get("sha256") != expected_hash:
            raise ValueError("reward group candidate identity/order mismatch")
        normalized.append(validate_raw_holistic_response(candidate))
    return {**value, "candidates": normalized}


class RewardClient:
    def __init__(
        self,
        endpoint: str,
        cache_path: str | Path,
        raw_log_path: str | Path,
        *,
        timeout: float = 120.0,
        max_attempts: int = 3,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.cache_path = Path(cache_path)
        self.raw_log_path = Path(raw_log_path)
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.request_count = 0
        self.cache_hits = 0
        self.network_attempts = 0
        self.retry_attempts = 0
        self.failed_requests = 0
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_path) as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS rewards "
                "(request_hash TEXT PRIMARY KEY, response_json TEXT NOT NULL, created REAL NOT NULL)"
            )

    def _cached(self, request_hash: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.cache_path) as database:
            row = database.execute(
                "SELECT response_json FROM rewards WHERE request_hash=?", (request_hash,)
            ).fetchone()
        return validate_reward_response(json.loads(row[0])) if row else None

    def _cached_group(
        self, request_hash: str, request: dict[str, Any]
    ) -> dict[str, Any] | None:
        with sqlite3.connect(self.cache_path) as database:
            row = database.execute(
                "SELECT response_json FROM rewards WHERE request_hash=?", (request_hash,)
            ).fetchone()
        return validate_reward_group_response(json.loads(row[0]), request) if row else None

    def _record(
        self,
        request_hash: str,
        request: dict[str, Any],
        raw: bytes,
        response: dict[str, Any],
    ) -> None:
        audit_request = {
            **request,
            "images": [
                {key: image[key] for key in ("role", "sha256", "path") if key in image}
                for image in request["images"]
            ],
        }
        entry = {
            "request_hash": request_hash,
            "request": audit_request,
            "raw_response_sha256": hashlib.sha256(raw).hexdigest(),
            "response": response,
        }
        with self.raw_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        with sqlite3.connect(self.cache_path) as database:
            database.execute(
                "INSERT OR IGNORE INTO rewards VALUES (?, ?, ?)",
                (request_hash, json.dumps(response, sort_keys=True), time.time()),
            )

    def score(self, request: dict[str, Any]) -> dict[str, Any]:
        self.request_count += 1
        request = {**request, "schema_version": int(request.get("schema_version", SCHEMA_VERSION))}
        request_hash = reward_request_hash(request)
        if cached := self._cached(request_hash):
            self.cache_hits += 1
            return cached
        body = _canonical({"request_hash": request_hash, **request})
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            self.network_attempts += 1
            if attempt > 1:
                self.retry_attempts += 1
            try:
                http_request = urllib.request.Request(
                    f"{self.endpoint}/v1/reward",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(http_request, timeout=self.timeout) as handle:
                    raw = handle.read()
                response = validate_reward_response(json.loads(raw))
                self._record(request_hash, request, raw, response)
                return response
            except (OSError, TypeError, ValueError, urllib.error.URLError) as error:
                last_error = error
                if attempt < self.max_attempts:
                    time.sleep(min(2 ** (attempt - 1), 8))
        self.failed_requests += 1
        raise RuntimeError(
            f"reward request {request_hash} failed after bounded retry"
        ) from last_error

    def score_group(self, request: dict[str, Any]) -> dict[str, Any]:
        self.request_count += 1
        request = {
            **request,
            "schema_version": int(
                request.get("schema_version", GROUP_SCHEMA_VERSION)
            ),
        }
        request_hash = reward_group_request_hash(request)
        if cached := self._cached_group(request_hash, request):
            self.cache_hits += 1
            return cached
        body = _canonical({"request_hash": request_hash, **request})
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            self.network_attempts += 1
            if attempt > 1:
                self.retry_attempts += 1
            try:
                http_request = urllib.request.Request(
                    f"{self.endpoint}/v1/reward_group",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(http_request, timeout=self.timeout) as handle:
                    raw = handle.read()
                response = validate_reward_group_response(json.loads(raw), request)
                self._record(request_hash, request, raw, response)
                return response
            except (OSError, TypeError, ValueError, urllib.error.URLError) as error:
                last_error = error
                if attempt < self.max_attempts:
                    time.sleep(min(2 ** (attempt - 1), 8))
        self.failed_requests += 1
        raise RuntimeError(
            f"reward group request {request_hash} failed after bounded retry"
        ) from last_error

    def stats(self) -> dict[str, int]:
        return {
            "request_count": self.request_count,
            "cache_hits": self.cache_hits,
            "network_attempts": self.network_attempts,
            "retry_attempts": self.retry_attempts,
            "failed_requests": self.failed_requests,
        }


def validate_reward_attestation(
    endpoint: str,
    *,
    model: str,
    model_revision: str,
    reward_prompt_sha256: str,
) -> dict[str, Any]:
    """Fail before policy allocation if the live reward contract differs."""

    with urllib.request.urlopen(f"{endpoint.rstrip('/')}/health", timeout=30) as handle:
        health = json.loads(handle.read())
    expected = {
        "ok": True,
        "model": model,
        "model_revision": model_revision,
        "reward_prompt_sha256": reward_prompt_sha256,
    }
    mismatches = {
        key: (health.get(key), value)
        for key, value in expected.items()
        if health.get(key) != value
    }
    implementation = str(health.get("implementation_sha256") or "")
    if mismatches or len(implementation) != 64:
        raise ValueError(
            "live reward service attestation mismatch: "
            f"fields={mismatches}, implementation_sha256={implementation!r}"
        )
    return health
