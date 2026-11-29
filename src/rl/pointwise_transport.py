"""Lossless, non-pickle tensor RPC for independent candidate rewards."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from src.rl.pointwise_batch_executor import executor_attestation

MAX_ERROR_BODY_BYTES = 8192
MAX_ERROR_MESSAGE_CHARS = 2048
SHARD_PARTITIONS = ((0, 1), (2, 3), (4, 5))
SHARD_RPC_CONTRACT = "k6-fixed-three-endpoint-k2-v1"
SHARD_CANDIDATE_MICROBATCH_SIZE = 1


def shard_topology_sha256() -> str:
    return payload_sha256(
        {
            "contract": SHARD_RPC_CONTRACT,
            "partitions": [list(value) for value in SHARD_PARTITIONS],
            "schema_version": 3,
        }
    )


def safe_error_message(value: str) -> str:
    """Bound exception text and suppress payload/credential-like diagnostic content.

    Never serialize a request or tensor while reporting an HTTP failure. Known
    sensitive markers suppress the entire message, rather than attempting to
    recover pieces from a potentially huge image/request representation.
    """
    text = str(value)
    sensitive = (
        r"data_b64|data:image|base64|authorization|bearer\s|api[_ -]?key|password|"
        r"hf_token|access[_ -]?token|secret|credential|"
        r"[\"'](?:condition|instruction|source|references|target)[\"']\s*:|"
        r"\b(?:hf_|sk-)[A-Za-z0-9_-]{12,}|\btensor\s*\(|"
        r"https?://[^\s/]+:[^\s/]+@"
    )
    if re.search(sensitive, text, flags=re.IGNORECASE):
        return "[redacted sensitive/payload-like exception message]"
    text = re.sub(r"[A-Za-z0-9+/=_-]{128,}", "[redacted long encoded value]", text)
    text = " ".join(text.split())
    if len(text) > MAX_ERROR_MESSAGE_CHARS:
        text = text[:MAX_ERROR_MESSAGE_CHARS] + " [truncated]"
    return text


def _http_error_detail(error: urllib.error.HTTPError) -> str:
    """Read only a bounded JSON error object; never echo arbitrary HTTP bodies."""
    try:
        raw = error.read(MAX_ERROR_BODY_BYTES + 1)
        if len(raw) > MAX_ERROR_BODY_BYTES:
            return "error JSON exceeded diagnostic size limit"
        value = json.loads(raw)
        if not isinstance(value, dict) or not isinstance(value.get("error"), str):
            return "unrecognized error JSON schema"
        kind = value.get("type", "RemoteError")
        if not isinstance(kind, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,127}", kind):
            kind = "RemoteError"
        return f"{kind}: {safe_error_message(value['error'])}"
    except Exception:  # noqa: BLE001 -- preserve HTTP failure even if diagnostics are unreadable
        return "unreadable or non-JSON error response"
    finally:
        error.close()


def tensor_to_wire(tensor: Tensor) -> dict[str, Any]:
    array = tensor.detach().float().cpu().contiguous().numpy().astype("<f4", copy=False)
    if array.ndim != 3 or array.shape[0] != 3 or not np.isfinite(array).all():
        raise ValueError("tensor wire requires finite RGB [3,H,W]")
    return {
        "encoding": "base64-f32le",
        "shape": list(array.shape),
        "data_b64": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def tensor_from_wire(value: dict[str, Any]) -> Tensor:
    if value.get("encoding") != "base64-f32le":
        raise ValueError("unsupported tensor wire encoding")
    shape = value.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or shape[0] != 3
        or any(type(size) is not int or not 0 < size <= 4096 for size in shape)
    ):
        raise ValueError("invalid tensor shape")
    expected = math.prod(shape) * 4
    encoded = value.get("data_b64", "")
    if not isinstance(encoded, str) or len(encoded) > 4 * ((expected + 2) // 3):
        raise ValueError("invalid tensor encoded length")
    payload = base64.b64decode(encoded, validate=True)
    if len(payload) != expected:
        raise ValueError("tensor byte count differs from declared shape")
    array = np.frombuffer(payload, dtype="<f4").reshape(shape).copy()
    if not np.isfinite(array).all():
        raise ValueError("tensor contains non-finite values")
    return torch.from_numpy(array)


def payload_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _validate_prefix_cache_metadata(
    metadata: dict[str, Any], attestation: dict[str, Any], *, batch_size: int
) -> None:
    enabled = attestation.get("causal_prefix_kv_cache_enabled") is True
    expected_contract = (
        "target-last-readonly-prefix-cache-v1" if enabled else "disabled"
    )
    if (
        metadata.get("causal_prefix_kv_cache_enabled") is not enabled
        or metadata.get("causal_prefix_kv_cache_contract") != expected_contract
        or metadata.get("causal_prefix_kv_cache_max_conditions") != 1
        or metadata.get("prefix_kv_cache_enabled") is not enabled
        or metadata.get("prefix_kv_cache_contract") != expected_contract
    ):
        raise ValueError("reward prefix KV cache attestation drift")
    if not enabled:
        return
    hashes = (
        "condition_sha256", "prompt_sha256", "input_ids_sha256",
        "prefix_token_ids_sha256", "identity_sha256",
        "prefix_kv_cache_storage_fingerprint_sha256",
    )
    identity_fields = (
        "condition_sha256", "prompt_sha256", "input_ids_sha256",
        "prefix_token_ids_sha256", "batch_size", "prefix_length",
        "target_start", "target_end", "suffix_length", "total_token_count",
    )
    if (
        metadata.get("prefix_kv_cache_read_only") is not True
        or metadata.get("prefix_kv_cache_condition_count") != 1
        or metadata.get("prefix_kv_cache_batch_size") != batch_size
        or metadata.get("batch_size") != batch_size
        or not isinstance(metadata.get("prefix_kv_cache_layer_count"), int)
        or metadata["prefix_kv_cache_layer_count"] < 1
        or any(
            not isinstance(metadata.get(name), str)
            or re.fullmatch(r"[0-9a-f]{64}", metadata[name]) is None
            for name in hashes
        )
        or metadata.get("prefix_length") != metadata.get("target_start")
        or not 0 < metadata.get("target_start", 0) < metadata.get("target_end", 0)
        or metadata.get("target_end", 0) >= metadata.get("total_token_count", 0)
        or metadata.get("suffix_length")
        != metadata.get("total_token_count", 0) - metadata.get("target_start", 0)
        or payload_sha256({name: metadata.get(name) for name in identity_fields})
        != metadata.get("identity_sha256")
    ):
        raise ValueError("reward prefix KV cache dynamic binding is invalid")


def _validate_pipeline_metadata(metadata: dict[str, Any], attestation: dict[str, Any]) -> None:
    if "pipeline_concurrency" not in attestation:
        return
    expected = executor_attestation(attestation["pipeline_concurrency"])
    if any(metadata.get(name) != value for name, value in expected.items()):
        raise ValueError("reward chunk executor attestation drift")
    if attestation["pipeline_concurrency"] == 2 and (
        attestation.get("candidate_microbatch_size") != 2
        or attestation.get("causal_prefix_kv_cache_enabled") is not True
        or attestation.get("requested_compute_dtype") != "float32"
    ):
        raise ValueError("reward pipeline concurrency recipe differs")


class PointwiseRewardClient:
    """One HTTP request == one candidate, with explicit image-gradient responses.

    Do not silently retry a scoring call or replay a cached diagnostic. Every successful
    call records the request/response identities, but never logs the image payloads.
    """

    def __init__(self, endpoint: str, log_path: Path, *, timeout: float = 300):
        self.endpoint = endpoint.rstrip("/")
        self.log_path = Path(log_path)
        self.timeout = timeout
        self.attestation: dict[str, Any] | None = None
        self.requests = 0
        self.completed_requests = 0
        self.gradient_requests = 0

    def stats(self) -> dict[str, Any]:
        return {
            "scope": "current_process_only",
            "requests": self.requests,
            "completed": self.completed_requests,
            "failed": self.requests - self.completed_requests,
            "gradient_requests": self.gradient_requests,
            "cache_hits": 0,
        }

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(self.endpoint + "/health", timeout=30) as response:
            return json.load(response)

    def score(
        self,
        condition: dict[str, Any],
        target: Tensor,
        *,
        mode: str,
        want_gradient: bool = False,
    ) -> dict[str, Any]:
        request = {
            "schema_version": 1,
            "mode": mode,
            "want_gradient": want_gradient,
            "condition": condition,
            "target": tensor_to_wire(target),
        }
        if mode not in {"json", "expectation"} or (want_gradient and mode != "expectation"):
            raise ValueError("invalid pointwise readout/gradient combination")
        if target.ndim != 3 or bool(((target < 0) | (target > 1)).any()):
            raise ValueError("reward target must be one float RGB image in [0,1]")
        digest = payload_sha256(request)
        started = time.monotonic()
        self.requests += 1
        self.gradient_requests += int(want_gradient)
        http_request = urllib.request.Request(
            self.endpoint + "/score",
            data=json.dumps(request, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            # No retry or fallback score: the distributed caller must fail closed.
            detail = _http_error_detail(error)
            raise RuntimeError(f"pointwise reward HTTP {error.code}: {detail}") from None
        if not isinstance(result, dict):
            raise TypeError("reward service returned a non-object")
        metadata = result.get("metadata", {})
        if metadata.get("request_sha256") != digest:
            raise ValueError("reward response is bound to a different input request")
        if self.attestation is not None:
            for name in (
                "model",
                "model_revision",
                "rubric_sha256",
                "protocol_sha256",
                "processor_sha256",
                "implementation_sha256",
                "max_context_tokens",
                "model_parameters_frozen",
                "model_training",
                "min_score_token_mass",
                "weight_dtype",
                "requested_compute_dtype",
                "tf32_matmul_allowed",
                "tf32_cudnn_allowed",
                "float32_matmul_precision",
                "nvidia_tf32_override",
                "body_weight_dtype",
                "head_weight_dtype",
                "vision_weight_dtype",
                "projector_weight_dtype",
                "language_body_weight_dtype",
                "vision_output_dtype_expected",
                "visual_bridge_output_dtype_expected",
                "logits_dtype",
                "score_compute_dtype",
                "precision_contract",
                "causal_prefix_kv_cache_enabled",
                "causal_prefix_kv_cache_contract",
                "causal_prefix_kv_cache_max_conditions",
                "eval_checkpoint_policy",
                "eval_checkpoint_vision_layers",
                "eval_checkpoint_language_layers",
            ):
                if name not in metadata or metadata[name] != self.attestation.get(name):
                    raise ValueError(f"reward service attestation drift: {name}")
            if self.attestation.get("requested_compute_dtype") in {
                "float32", "float32_tf32", "bfloat16_fp32_head", "float16_fp32_head",
                "float16_llm_fp32_vision_head",
                "float16_vision_fp32_llm_head",
            } and metadata.get("logits_dtype_observed") != "torch.float32":
                raise ValueError("reward service did not observe required FP32 logits")
            if self.attestation.get("requested_compute_dtype") == (
                "float16_llm_fp32_vision_head"
            ) and (
                metadata.get("vision_output_dtype_observed") != "torch.float32"
                or metadata.get("visual_bridge_output_dtype_observed") != "torch.float16"
            ):
                raise ValueError("reward service split-precision bridge dtype drift")
            if self.attestation.get("requested_compute_dtype") == (
                "float16_vision_fp32_llm_head"
            ) and (
                metadata.get("vision_output_dtype_observed") != "torch.float16"
                or metadata.get("visual_bridge_output_dtype_observed") != "torch.float32"
            ):
                raise ValueError("reward service vision-FP16 bridge dtype drift")
            _validate_prefix_cache_metadata(metadata, self.attestation, batch_size=1)
            _validate_pipeline_metadata(metadata, self.attestation)
        if "candidates_per_request" in metadata and metadata["candidates_per_request"] != 1:
            raise ValueError("singleton reward response does not attest one candidate")
        for name in ("score", "expected_score", "discrete_score", "score_token_mass"):
            if not math.isfinite(float(result.get(name, float("nan")))):
                raise ValueError(f"missing/non-finite reward field {name}")
        if not 1 <= result["score"] <= 5 or not 1 <= result["expected_score"] <= 5:
            raise ValueError("pointwise score is outside the pinned 1–5 scale")
        if result["discrete_score"] not in (1, 2, 3, 4, 5):
            raise ValueError("discrete score is not a rating token")
        expected_score = result["discrete_score"] if mode == "json" else result["expected_score"]
        if not math.isclose(result["score"], expected_score, abs_tol=1e-6):
            raise ValueError("service selected the wrong score readout")
        probabilities = result.get("score_probs", [])
        if (
            len(probabilities) != 5
            or any(not math.isfinite(float(p)) or not 0 <= p <= 1 for p in probabilities)
            or not math.isclose(sum(probabilities), 1, abs_tol=1e-5)
        ):
            raise ValueError("invalid score-token probability distribution")
        if not math.isclose(
            sum((i + 1) * p for i, p in enumerate(probabilities)),
            result["expected_score"],
            abs_tol=1e-5,
        ):
            raise ValueError("score-token expectation arithmetic mismatch")
        gradient = result.get("image_gradient")
        if want_gradient:
            decoded = tensor_from_wire(gradient)
            if decoded.shape != target.shape:
                raise ValueError("image gradient has incorrect shape")
        elif gradient is not None:
            raise ValueError("scalar-only request unexpectedly returned a gradient")
        record = {
            "request_sha256": digest,
            "response_sha256": payload_sha256(result),
            "mode": mode,
            "want_gradient": want_gradient,
            "elapsed_seconds": time.monotonic() - started,
            **{key: value for key, value in result.items() if key != "image_gradient"},
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self.completed_requests += 1
        return result

    def score_batch(
        self,
        condition: dict[str, Any],
        targets: list[Tensor],
        *,
        mode: str,
        want_gradient: bool = False,
    ) -> list[dict[str, Any]]:
        """Score exactly K=6 independent targets in one hash-bound RPC."""
        if len(targets) != 6 or any(
            target.ndim != 3 or bool(((target < 0) | (target > 1)).any()) for target in targets
        ):
            raise ValueError("formal reward batch requires six finite RGB targets")
        if mode not in {"json", "expectation"} or (want_gradient and mode != "expectation"):
            raise ValueError("invalid batched reward mode")
        request = {
            "schema_version": 2,
            "mode": mode,
            "want_gradient": want_gradient,
            "condition": condition,
            "targets": [tensor_to_wire(target) for target in targets],
        }
        digest = payload_sha256(request)
        started = time.monotonic()
        self.requests += 1
        self.gradient_requests += int(want_gradient)
        http_request = urllib.request.Request(
            self.endpoint + "/score-batch",
            data=json.dumps(request, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            detail = _http_error_detail(error)
            raise RuntimeError(f"pointwise reward HTTP {error.code}: {detail}") from None
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 2
            or payload.get("batch_request_sha256") != digest
            or payload.get("candidate_count") != 6
            or not isinstance(payload.get("results"), list)
            or len(payload["results"]) != 6
        ):
            raise ValueError("batched reward response binding/schema differs")
        results = payload["results"]
        for index, (result, target) in enumerate(zip(results, targets, strict=True)):
            metadata = result.get("metadata", {})
            if (
                metadata.get("batch_request_sha256") != digest
                or metadata.get("batch_index") != index
                or metadata.get("candidates_per_request") != 6
                or metadata.get("candidate_microbatch_size")
                != (self.attestation or {}).get("candidate_microbatch_size")
                or not 1 <= metadata.get("true_batch_size", 0)
                <= metadata.get("candidate_microbatch_size", 0)
                or not 0 <= metadata.get("candidate_index", -1)
                < metadata.get("true_batch_size", 0)
            ):
                raise ValueError("batched candidate response binding differs")
            if self.attestation is not None:
                for name in (
                    "model", "model_revision", "rubric_sha256", "protocol_sha256",
                    "processor_sha256", "implementation_sha256", "candidates_per_request",
                    "candidate_microbatch_size", "max_context_tokens",
                    "model_parameters_frozen", "model_training", "min_score_token_mass",
                    "weight_dtype", "requested_compute_dtype", "tf32_matmul_allowed",
                    "tf32_cudnn_allowed", "float32_matmul_precision",
                    "nvidia_tf32_override", "body_weight_dtype", "head_weight_dtype",
                    "vision_weight_dtype", "projector_weight_dtype",
                    "language_body_weight_dtype", "vision_output_dtype_expected",
                    "visual_bridge_output_dtype_expected",
                    "logits_dtype", "score_compute_dtype", "precision_contract",
                    "causal_prefix_kv_cache_enabled",
                    "causal_prefix_kv_cache_contract",
                    "causal_prefix_kv_cache_max_conditions",
                    "eval_checkpoint_policy", "eval_checkpoint_vision_layers",
                    "eval_checkpoint_language_layers",
                ):
                    if name not in metadata or metadata[name] != self.attestation.get(name):
                        raise ValueError(f"batched reward attestation drift: {name}")
                if self.attestation.get("requested_compute_dtype") in {
                    "float32", "float32_tf32", "bfloat16_fp32_head", "float16_fp32_head",
                    "float16_llm_fp32_vision_head",
                    "float16_vision_fp32_llm_head",
                } and metadata.get("logits_dtype_observed") != "torch.float32":
                    raise ValueError(
                        "batched reward service did not observe required FP32 logits"
                    )
                if self.attestation.get("requested_compute_dtype") == (
                    "float16_llm_fp32_vision_head"
                ) and (
                    metadata.get("vision_output_dtype_observed") != "torch.float32"
                    or metadata.get("visual_bridge_output_dtype_observed") != "torch.float16"
                ):
                    raise ValueError("batched reward split-precision bridge dtype drift")
                if self.attestation.get("requested_compute_dtype") == (
                    "float16_vision_fp32_llm_head"
                ) and (
                    metadata.get("vision_output_dtype_observed") != "torch.float16"
                    or metadata.get("visual_bridge_output_dtype_observed") != "torch.float32"
                ):
                    raise ValueError("batched reward vision-FP16 bridge dtype drift")
                _validate_prefix_cache_metadata(
                    metadata, self.attestation, batch_size=metadata["true_batch_size"]
                )
                _validate_pipeline_metadata(metadata, self.attestation)
            for name in ("score", "expected_score", "discrete_score", "score_token_mass"):
                if not math.isfinite(float(result.get(name, float("nan")))):
                    raise ValueError(f"missing/non-finite batched reward field {name}")
            if (
                not 1 <= result["score"] <= 5
                or not 1 <= result["expected_score"] <= 5
                or result["discrete_score"] not in (1, 2, 3, 4, 5)
            ):
                raise ValueError("batched reward is outside the pinned 1-5 scale")
            if result["score_token_mass"] < (self.attestation or {}).get(
                "min_score_token_mass", 0
            ):
                raise ValueError("batched score-token mass violates service minimum")
            selected = (
                result["discrete_score"] if mode == "json" else result["expected_score"]
            )
            if not math.isclose(result["score"], selected, abs_tol=1e-6):
                raise ValueError("batched service selected the wrong score readout")
            try:
                json_score = json.loads(result.get("json_text", ""))["score"]
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                raise ValueError("batched service returned invalid constrained JSON") from error
            if json_score != result["discrete_score"]:
                raise ValueError("batched constrained JSON differs from discrete score")
            probabilities = result.get("score_probs", [])
            if (
                len(probabilities) != 5
                or any(not math.isfinite(float(p)) or not 0 <= p <= 1 for p in probabilities)
                or not math.isclose(sum(probabilities), 1, abs_tol=1e-5)
                or not math.isclose(
                    sum((i + 1) * p for i, p in enumerate(probabilities)),
                    result["expected_score"], abs_tol=1e-5,
                )
            ):
                raise ValueError("invalid batched score-token distribution")
            gradient = result.get("image_gradient")
            if want_gradient:
                decoded = tensor_from_wire(gradient)
                if decoded.shape != target.shape:
                    raise ValueError("batched image gradient has incorrect shape")
            elif gradient is not None:
                raise ValueError("scalar batch unexpectedly returned gradients")
        record = {
            "batch_request_sha256": digest,
            "response_sha256": payload_sha256(payload),
            "mode": mode, "want_gradient": want_gradient,
            "candidate_count": 6, "elapsed_seconds": time.monotonic() - started,
            "results": [{k: v for k, v in result.items() if k != "image_gradient"}
                        for result in results],
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self.completed_requests += 1
        return results

    def score_shard(
        self,
        condition: dict[str, Any],
        targets: list[Tensor],
        *,
        global_indices: tuple[int, int],
        logical_batch_sha256: str,
        logical_target_sha256: tuple[str, ...],
        mode: str,
        want_gradient: bool = False,
    ) -> list[dict[str, Any]]:
        """Score one attested K=2 shard; callers coordinate all three shards."""
        if self.attestation is None:
            raise RuntimeError("shard scoring requires a health attestation")
        shard_index = self.attestation.get("shard_index")
        expected_indices = (
            SHARD_PARTITIONS[shard_index]
            if type(shard_index) is int and 0 <= shard_index < len(SHARD_PARTITIONS)
            else None
        )
        if (
            self.attestation.get("shard_rpc") is not True
            or self.attestation.get("shard_rpc_contract") != SHARD_RPC_CONTRACT
            or self.attestation.get("shard_topology_sha256") != shard_topology_sha256()
            or tuple(global_indices) != expected_indices
        ):
            raise ValueError("reward shard topology attestation differs")
        if (
            len(targets) != 2
            or any(
                target.ndim != 3 or bool(((target < 0) | (target > 1)).any())
                for target in targets
            )
            or mode not in {"json", "expectation"}
            or (want_gradient and mode != "expectation")
            or re.fullmatch(r"[0-9a-f]{64}", logical_batch_sha256) is None
            or len(logical_target_sha256) != 6
            or any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in logical_target_sha256)
        ):
            raise ValueError("invalid pointwise K=2 shard request")
        target_wires = [tensor_to_wire(target) for target in targets]
        if any(
            payload_sha256(wire) != logical_target_sha256[index]
            for wire, index in zip(target_wires, global_indices, strict=True)
        ):
            raise ValueError("K2 shard targets differ from the logical target manifest")
        request = {
            "schema_version": 3,
            "mode": mode,
            "want_gradient": want_gradient,
            "condition": condition,
            "targets": target_wires,
            "shard_index": shard_index,
            "global_indices": list(global_indices),
            "logical_batch_sha256": logical_batch_sha256,
            "logical_target_sha256": list(logical_target_sha256),
            "shard_topology_sha256": shard_topology_sha256(),
        }
        digest = payload_sha256(request)
        started = time.monotonic()
        self.requests += 1
        self.gradient_requests += int(want_gradient)
        http_request = urllib.request.Request(
            self.endpoint + "/score-shard",
            data=json.dumps(request, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            detail = _http_error_detail(error)
            raise RuntimeError(f"pointwise shard HTTP {error.code}: {detail}") from None
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 3
            or payload.get("shard_request_sha256") != digest
            or payload.get("logical_batch_sha256") != logical_batch_sha256
            or payload.get("shard_topology_sha256") != shard_topology_sha256()
            or payload.get("shard_index") != shard_index
            or payload.get("global_indices") != list(global_indices)
            or payload.get("candidate_count") != 2
            or not isinstance(payload.get("results"), list)
            or len(payload["results"]) != 2
        ):
            raise ValueError("reward shard response binding/schema differs")
        results = payload["results"]
        static_keys = (
            "model",
            "model_revision",
            "rubric_sha256",
            "protocol_sha256",
            "processor_sha256",
            "implementation_sha256",
            "max_context_tokens",
            "model_parameters_frozen",
            "model_training",
            "min_score_token_mass",
            "weight_dtype",
            "requested_compute_dtype",
            "tf32_matmul_allowed",
            "tf32_cudnn_allowed",
            "float32_matmul_precision",
            "nvidia_tf32_override",
            "body_weight_dtype",
            "head_weight_dtype",
            "vision_weight_dtype",
            "projector_weight_dtype",
            "language_body_weight_dtype",
            "vision_output_dtype_expected",
            "visual_bridge_output_dtype_expected",
            "logits_dtype",
            "score_compute_dtype",
            "precision_contract",
            "causal_prefix_kv_cache_enabled",
            "causal_prefix_kv_cache_contract",
            "causal_prefix_kv_cache_max_conditions",
            "eval_checkpoint_policy",
            "eval_checkpoint_vision_layers",
            "eval_checkpoint_language_layers",
        )
        for offset, (result, target, global_index) in enumerate(
            zip(results, targets, global_indices, strict=True)
        ):
            if not isinstance(result, dict):
                raise TypeError("reward shard candidate is not an object")
            metadata = result.get("metadata", {})
            if (
                metadata.get("shard_request_sha256") != digest
                or metadata.get("logical_batch_sha256") != logical_batch_sha256
                or metadata.get("shard_topology_sha256") != shard_topology_sha256()
                or metadata.get("shard_rpc_contract") != SHARD_RPC_CONTRACT
                or metadata.get("shard_index") != shard_index
                or metadata.get("shard_offset") != offset
                or metadata.get("global_index") != global_index
                or metadata.get("candidates_per_request") != 2
                or metadata.get("logical_candidates_per_condition") != 6
                or metadata.get("candidate_microbatch_size")
                != SHARD_CANDIDATE_MICROBATCH_SIZE
                or metadata.get("true_batch_size")
                != SHARD_CANDIDATE_MICROBATCH_SIZE
                or metadata.get("candidate_index") != 0
                or any(
                    metadata.get(name) != self.attestation.get(name)
                    for name in static_keys
                )
            ):
                raise ValueError("reward shard candidate binding/attestation differs")
            if metadata.get("logits_dtype_observed") != "torch.float32":
                raise ValueError("reward shard did not observe required FP32 logits")
            _validate_prefix_cache_metadata(
                metadata,
                self.attestation,
                batch_size=SHARD_CANDIDATE_MICROBATCH_SIZE,
            )
            _validate_pipeline_metadata(metadata, self.attestation)
            for name in ("score", "expected_score", "discrete_score", "score_token_mass"):
                if not math.isfinite(float(result.get(name, float("nan")))):
                    raise ValueError(f"missing/non-finite shard reward field {name}")
            probabilities = result.get("score_probs", [])
            if (
                not 1 <= result["score"] <= 5
                or not 1 <= result["expected_score"] <= 5
                or result["discrete_score"] not in (1, 2, 3, 4, 5)
                or len(probabilities) != 5
                or any(
                    not math.isfinite(float(value)) or not 0 <= value <= 1
                    for value in probabilities
                )
                or not math.isclose(sum(probabilities), 1, abs_tol=1e-5)
                or not math.isclose(
                    sum((index + 1) * value for index, value in enumerate(probabilities)),
                    result["expected_score"],
                    abs_tol=1e-5,
                )
            ):
                raise ValueError("invalid shard score-token result")
            selected = result["discrete_score"] if mode == "json" else result["expected_score"]
            if not math.isclose(result["score"], selected, abs_tol=1e-6):
                raise ValueError("reward shard selected the wrong readout")
            gradient = result.get("image_gradient")
            if want_gradient:
                if tensor_from_wire(gradient).shape != target.shape:
                    raise ValueError("reward shard image gradient has incorrect shape")
            elif gradient is not None:
                raise ValueError("scalar reward shard unexpectedly returned gradients")
        record = {
            "schema_version": 3,
            "shard_request_sha256": digest,
            "logical_batch_sha256": logical_batch_sha256,
            "response_sha256": payload_sha256(payload),
            "shard_index": shard_index,
            "global_indices": list(global_indices),
            "mode": mode,
            "want_gradient": want_gradient,
            "candidate_count": 2,
            "elapsed_seconds": time.monotonic() - started,
            "results": [
                {key: value for key, value in result.items() if key != "image_gradient"}
                for result in results
            ],
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self.completed_requests += 1
        return results


class PointwiseRewardShardCoordinator:
    """One logical K=6 call fan-outs to three fixed, concurrent K=2 endpoints."""

    def __init__(
        self,
        endpoints: tuple[str, str, str],
        log_dir: Path,
        *,
        timeout: float = 300,
    ) -> None:
        if len(endpoints) != 3 or len(set(endpoints)) != 3:
            raise ValueError("K2x3 coordinator requires three distinct endpoints")
        self.clients = tuple(
            PointwiseRewardClient(
                endpoint,
                Path(log_dir) / f"pointwise-shard{index}-requests.jsonl",
                timeout=timeout,
            )
            for index, endpoint in enumerate(endpoints)
        )
        health = [client.health() for client in self.clients]
        ignored = {
            "shard_index",
            "shard_global_indices",
            "candidates_per_request",
        }
        common = {key: value for key, value in health[0].items() if key not in ignored}
        for index, (client, value) in enumerate(zip(self.clients, health, strict=True)):
            if (
                value.get("status") != "ok"
                or value.get("shard_rpc") is not True
                or value.get("shard_rpc_contract") != SHARD_RPC_CONTRACT
                or value.get("shard_topology_sha256") != shard_topology_sha256()
                or value.get("shard_index") != index
                or value.get("shard_global_indices") != list(SHARD_PARTITIONS[index])
                or value.get("candidates_per_request") != 2
                or value.get("true_batch_rpc") is not True
                or value.get("candidate_microbatch_size")
                != SHARD_CANDIDATE_MICROBATCH_SIZE
                or value.get("requested_compute_dtype") != "float32"
                or value.get("causal_prefix_kv_cache_enabled") is not True
                or value.get("pipeline_concurrency") != 1
                or {key: item for key, item in value.items() if key not in ignored}
                != common
            ):
                raise RuntimeError("K2x3 reward endpoint topology/attestation mismatch")
            client.attestation = value
        self.attestation = {
            **common,
            "candidates_per_request": 6,
            "true_batch_rpc": True,
            "candidate_microbatch_size": SHARD_CANDIDATE_MICROBATCH_SIZE,
            "distributed_shard_rpc": True,
            "shard_rpc_contract": SHARD_RPC_CONTRACT,
            "shard_topology_sha256": shard_topology_sha256(),
            "shard_count": 3,
            "shard_partitions": [list(value) for value in SHARD_PARTITIONS],
            "replica_endpoints": [client.endpoint for client in self.clients],
            "physical_requests_per_logical": 3,
        }
        self.logical_requests = 0
        self.completed_logical_requests = 0
        self.logical_gradient_requests = 0

    def health(self) -> dict[str, Any]:
        return dict(self.attestation)

    def stats(self) -> dict[str, Any]:
        physical = [client.stats() for client in self.clients]
        return {
            "scope": "current_process_only",
            "transport": SHARD_RPC_CONTRACT,
            "logical_requests": self.logical_requests,
            "logical_completed": self.completed_logical_requests,
            "logical_failed": self.logical_requests - self.completed_logical_requests,
            "logical_gradient_requests": self.logical_gradient_requests,
            "physical_requests": sum(value["requests"] for value in physical),
            "physical_completed": sum(value["completed"] for value in physical),
            "physical_failed": sum(value["failed"] for value in physical),
            "physical_gradient_requests": sum(
                value["gradient_requests"] for value in physical
            ),
            "endpoints": physical,
        }

    def score_batch(
        self,
        condition: dict[str, Any],
        targets: list[Tensor],
        *,
        mode: str,
        want_gradient: bool = False,
    ) -> list[dict[str, Any]]:
        if len(targets) != 6:
            raise ValueError("K2x3 coordinator requires exactly six targets")
        logical_request = {
            "schema_version": 3,
            "contract": SHARD_RPC_CONTRACT,
            "shard_topology_sha256": shard_topology_sha256(),
            "mode": mode,
            "want_gradient": want_gradient,
            "condition_sha256": payload_sha256(condition),
            "logical_target_sha256": [
                payload_sha256(tensor_to_wire(target)) for target in targets
            ],
        }
        logical_digest = payload_sha256(logical_request)
        self.logical_requests += 1
        self.logical_gradient_requests += int(want_gradient)
        responses: list[dict[str, Any] | None] = [None] * 6
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="reward-k2-shard") as pool:
            futures = {
                pool.submit(
                    client.score_shard,
                    condition,
                    [targets[index] for index in partition],
                    global_indices=partition,
                    logical_batch_sha256=logical_digest,
                    logical_target_sha256=tuple(logical_request["logical_target_sha256"]),
                    mode=mode,
                    want_gradient=want_gradient,
                ): shard_index
                for shard_index, (client, partition) in enumerate(
                    zip(self.clients, SHARD_PARTITIONS, strict=True)
                )
            }
            for future in as_completed(futures):
                shard_index = futures[future]
                try:
                    shard_results = future.result()
                    for global_index, result in zip(
                        SHARD_PARTITIONS[shard_index], shard_results, strict=True
                    ):
                        if responses[global_index] is not None:
                            raise RuntimeError("duplicate global reward shard result")
                        responses[global_index] = result
                except Exception as error:  # noqa: BLE001 -- aggregate every shard failure
                    failures.append(
                        f"shard{shard_index}:{type(error).__name__}:{safe_error_message(error)}"
                    )
        if failures:
            raise RuntimeError("K2x3 reward stage failed: " + "; ".join(sorted(failures)))
        if any(result is None for result in responses):
            raise RuntimeError("K2x3 reward stage returned an incomplete global index set")
        self.completed_logical_requests += 1
        return [result for result in responses if result is not None]
