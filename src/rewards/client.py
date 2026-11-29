"""Strict cached client for the E5 pointwise reward service."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.rewards.normalization import RewardNormalization, combine_standardized


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _http_error_detail(error: urllib.error.HTTPError) -> str:
    """Retain a bounded service cause without copying requests or image data."""
    try:
        body = error.read(4097)
        if len(body) > 4096:
            return "service error body exceeded diagnostic limit"
        value = json.loads(body)
        detail = value.get("detail") if isinstance(value, dict) else None
        if not isinstance(detail, str):
            return "service error detail unavailable"
        detail = " ".join(detail.split())
        if (
            not detail
            or len(detail) > 240
            or re.search(
                r"data:image|base64|bearer|token|password|secret|credential|api[_ -]?key|"
                r"https?://|[A-Za-z0-9+/=_-]{64,}",
                detail,
                flags=re.IGNORECASE,
            )
            or not re.fullmatch(r"[A-Za-z0-9 ,.:;()_\-/\[\]]+", detail)
        ):
            return "service error detail redacted"
        return detail
    except (OSError, UnicodeError, ValueError):
        return "service error detail unavailable"
    finally:
        error.close()


class E5RewardClient:
    def __init__(
        self,
        endpoint: str,
        cache_path: str | Path,
        raw_log_path: str | Path,
        normalizations: Mapping[str, RewardNormalization],
        *,
        components: Sequence[str] | None = None,
        expected_bindings: Mapping[str, Mapping[str, str]] | None = None,
        route: str | None = None,
        timeout: float = 300.0,
    ):
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("reward endpoint must be HTTP(S)")
        self.endpoint = endpoint.rstrip("/")
        self.cache_path = Path(cache_path)
        self.raw_log_path = Path(raw_log_path)
        self.normalizations = dict(normalizations)
        self.components = tuple(components or self.normalizations)
        self.expected_bindings = dict(expected_bindings or {})
        self.route = route or "unspecified"
        if not self.components or len(set(self.components)) != len(self.components):
            raise ValueError("reward client requires distinct component names")
        if self.normalizations:
            if set(self.components) != set(self.normalizations):
                raise ValueError("normalization components differ from reward components")
        elif len(self.components) != 1:
            raise ValueError("raw reward client requires exactly one component")
        if self.expected_bindings and set(self.expected_bindings) != set(self.components):
            raise ValueError("expected reward service bindings differ from reward components")
        if not self.normalizations and not self.expected_bindings:
            raise ValueError("raw reward client requires pinned service bindings")
        self.timeout = timeout
        self.request_count = 0
        self.cache_hits = 0
        self.bindings: dict[str, dict[str, Any]] = {}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_path) as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS rewards "
                "(request_hash TEXT PRIMARY KEY, response_json TEXT NOT NULL)"
            )
        self._attest()

    def _attest(self) -> None:
        with urllib.request.urlopen(f"{self.endpoint}/health", timeout=self.timeout) as handle:
            value = json.loads(handle.read())
        components = value.get("components") if isinstance(value, dict) else None
        if (
            not isinstance(value, dict)
            or value.get("status") != "ok"
            or not isinstance(components, dict)
        ):
            raise ValueError("E5 reward service health attestation is invalid")
        for name in self.components:
            binding = components.get(name)
            if not isinstance(binding, dict) or not binding.get("model") or not binding.get("revision"):
                raise ValueError(f"reward service lacks a complete binding: {name}")
            normalization = self.normalizations.get(name)
            expected = self.expected_bindings.get(name)
            if expected and any(binding.get(field) != expected[field]
                                for field in ("kind", "model", "revision")):
                raise ValueError(f"reward service binding differs from pinned config: {name}")
            if normalization and (binding.get("model"), binding.get("revision")) != (
                normalization.model, normalization.model_revision,
            ):
                raise ValueError(f"reward service binding differs from normalization: {name}")
            self.bindings[name] = dict(binding)

    def score(
        self,
        *,
        prompt: str,
        candidates: Sequence[str],
        condition_images: Sequence[str],
        components: Sequence[str],
    ) -> tuple[list[float], dict[str, list[float]]]:
        names = tuple(components)
        if not names or len(names) != len(set(names)) or set(names) != set(self.components):
            raise ValueError("reward request must exactly match frozen reward components")
        request = {
            "version": 1,
            "prompt": prompt,
            "candidates": list(candidates),
            "condition_images": list(condition_images),
            "components": list(names),
        }
        digest = hashlib.sha256(_canonical(request)).hexdigest()
        with sqlite3.connect(self.cache_path) as database:
            row = database.execute(
                "SELECT response_json FROM rewards WHERE request_hash=?", (digest,)
            ).fetchone()
        if row:
            response = json.loads(row[0])
            self.cache_hits += 1
        else:
            http_request = urllib.request.Request(
                f"{self.endpoint}/v1/e5/score",
                data=_canonical(request),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(http_request, timeout=self.timeout) as handle:
                    payload = handle.read()
            except urllib.error.HTTPError as error:
                code = error.code
                detail = _http_error_detail(error)
                raise RuntimeError(
                    f"E5 reward HTTP {code} request_id={digest[:16]} "
                    f"route={self.route} components={','.join(names)}: {detail}"
                ) from None
            response = json.loads(payload)
            with sqlite3.connect(self.cache_path) as database:
                database.execute(
                    "INSERT INTO rewards(request_hash,response_json) VALUES (?,?)",
                    (digest, json.dumps(response, sort_keys=True)),
                )
        self.request_count += 1
        raw = response.get("raw_scores")
        if (
            int(response.get("version", -1)) != 1
            or not isinstance(raw, dict)
            or set(raw) != set(names)
        ):
            raise ValueError("reward response does not match the requested component schema")
        count = len(candidates)
        component_values = {name: [float(value) for value in raw[name]] for name in names}
        if any(len(values) != count or not all(map(math.isfinite, values))
               for values in component_values.values()):
            raise ValueError("reward response contains missing or non-finite candidate scores")
        combined = []
        standardized_log = {name: [] for name in names} if self.normalizations else {}
        for index in range(count):
            if self.normalizations:
                value, standardized = combine_standardized(
                    {name: component_values[name][index] for name in names}, self.normalizations
                )
            else:
                value, standardized = component_values[names[0]][index], {}
            combined.append(value)
            for name, score in standardized.items():
                standardized_log[name].append(score)
        with self.raw_log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "request_hash": digest,
                        "components": list(names),
                        "raw_scores": component_values,
                        "component_details": response.get("details", {}),
                        "standardized_scores": standardized_log,
                        "combined_equal_weight": combined,
                        "reward_processing": "standardized" if self.normalizations else "raw",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        return combined, component_values

    def stats(self) -> dict[str, Any]:
        return {
            "requests": self.request_count,
            "cache_hits": self.cache_hits,
            "bindings": self.bindings,
        }
