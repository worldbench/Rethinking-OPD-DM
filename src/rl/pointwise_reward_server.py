"""Microbatched local scorer RPC; lossless float32 tensors, never pickle or collages.

POST /score accepts schema_version/mode/want_gradient/condition/target. The condition
contains instruction, source (nullable), references and reference_roles. Both scalar
and gradient methods consume exactly the same float32 input tensor representation.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from src.rl.pointwise_batch_executor import execute_k6_chunks, executor_attestation
from src.rl.gpu_identity import canonical_gpu_uuid
from src.rl.pointwise_reward import InternVLPointwiseScorer, PointwiseCondition
from src.rl.pointwise_transport import (
    SHARD_CANDIDATE_MICROBATCH_SIZE,
    SHARD_PARTITIONS,
    SHARD_RPC_CONTRACT,
    payload_sha256,
    safe_error_message,
    shard_topology_sha256,
    tensor_from_wire,
    tensor_to_wire,
)
from src.rl.reward_rubric import load_rubric

MAX_REQUEST_BYTES = 256 * 1024 * 1024


def _image_from_wire(value: Any) -> torch.Tensor:
    if not isinstance(value, dict) or set(value) != {"encoding", "shape", "data_b64"}:
        raise ValueError("image tensor wire must contain encoding, shape, data_b64 only")
    tensor = tensor_from_wire(value)
    if not bool(((tensor >= 0) & (tensor <= 1)).all()):
        raise ValueError("image wire values must lie in [0,1]")
    return tensor


class PointwiseRewardService:
    """One lock per true microbatch bounds 38B activation memory."""

    def __init__(
        self, scorer: InternVLPointwiseScorer, *, microbatch_size: int = 2,
        batch_enabled: bool = False, pipeline_concurrency: int = 1,
        cuda_devices: tuple[int, ...] = (),
        shard_index: int | None = None,
    ) -> None:
        if microbatch_size not in (1, 2, 3, 6):
            raise ValueError("candidate microbatch size must divide K=6")
        self.scorer = scorer
        self.lock = threading.Lock()
        self.microbatch_size = microbatch_size
        self.batch_enabled = batch_enabled
        self.pipeline_concurrency = pipeline_concurrency
        self.cuda_devices = cuda_devices
        self.resource_reset_unix: float | None = None
        if shard_index is not None and (
            batch_enabled
            or pipeline_concurrency != 1
            or microbatch_size != SHARD_CANDIDATE_MICROBATCH_SIZE
            or shard_index not in range(3)
            or scorer.requested_compute_dtype != "float32"
            or not scorer.enable_prefix_kv_cache
        ):
            raise ValueError(
                "K2 shard service requires the exact full-FP32 prefix-KV singleton recipe"
            )
        self.shard_index = shard_index
        if pipeline_concurrency == 2 and (
            not batch_enabled
            or microbatch_size != 2
            or scorer.requested_compute_dtype != "float32"
            or not scorer.enable_prefix_kv_cache
            or scorer.model.training
            or any(parameter.requires_grad for parameter in scorer.model.parameters())
        ):
            raise ValueError(
                "pipeline concurrency 2 requires frozen eval full-FP32 prefix-KV microbatch-2"
            )
        executor_attestation(pipeline_concurrency)
        # Scorer construction/model loading is already complete.  Exclude its
        # transient allocator high-water mark, while retaining resident model
        # memory as the new baseline.  All subsequent warmup/probe RPCs count.
        if self.cuda_devices and torch.cuda.is_available():
            for device in self.cuda_devices:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            self.resource_reset_unix = time.time()

    def health(self) -> dict[str, Any]:
        value = {
            "status": "ok", **self.scorer.attestation(), "gradient_rpc": True,
            "resource_endpoint": self.resource_reset_unix is not None,
            "resource_schema_version": 1,
            "resource_reset_phase": "after_model_load_before_first_rpc",
            **executor_attestation(self.pipeline_concurrency),
        }
        if self.batch_enabled:
            value.update(candidates_per_request=6, true_batch_rpc=True,
                         candidate_microbatch_size=self.microbatch_size)
        if self.shard_index is not None:
            value.update(
                candidates_per_request=2,
                true_batch_rpc=True,
                candidate_microbatch_size=self.microbatch_size,
                shard_rpc=True,
                shard_rpc_contract=SHARD_RPC_CONTRACT,
                shard_topology_sha256=shard_topology_sha256(),
                shard_index=self.shard_index,
                shard_global_indices=list(SHARD_PARTITIONS[self.shard_index]),
            )
        return value

    def resources(self) -> dict[str, Any]:
        """Return a hash-bound, read-only post-load CUDA memory snapshot."""
        if (
            self.resource_reset_unix is None
            or len(self.cuda_devices) != 2
            or not torch.cuda.is_available()
        ):
            raise RuntimeError("reward resource accounting was not initialized on two GPUs")
        with self.lock:
            devices = []
            for local_index in self.cuda_devices:
                torch.cuda.synchronize(local_index)
                properties = torch.cuda.get_device_properties(local_index)
                allocated = int(torch.cuda.memory_allocated(local_index))
                reserved = int(torch.cuda.memory_reserved(local_index))
                peak = int(torch.cuda.max_memory_reserved(local_index))
                total = int(properties.total_memory)
                uuid = canonical_gpu_uuid(str(getattr(properties, "uuid", "")))
                if (
                    not uuid
                    or not 0 <= allocated <= reserved <= peak <= total
                ):
                    raise RuntimeError("reward resource snapshot is internally inconsistent")
                devices.append({
                    "local_device_index": local_index,
                    "gpu_uuid": uuid,
                    "total_memory_bytes": total,
                    "memory_allocated_bytes": allocated,
                    "memory_reserved_bytes": reserved,
                    "peak_reserved_bytes": peak,
                    "peak_margin_bytes": total - peak,
                })
            payload = {
                "schema_version": 1,
                "status": "ok",
                "read_only": True,
                "reset_phase": "after_model_load_before_first_rpc",
                "resource_reset_unix": self.resource_reset_unix,
                "snapshot_unix": time.time(),
                "shard_rpc_contract": SHARD_RPC_CONTRACT
                if self.shard_index is not None else "disabled",
                "shard_topology_sha256": shard_topology_sha256()
                if self.shard_index is not None else None,
                "shard_index": self.shard_index,
                "devices": devices,
                "service_health_sha256": payload_sha256(self.health()),
            }
            return {**payload, "snapshot_sha256": payload_sha256(payload)}

    @staticmethod
    def _condition(request: Any) -> PointwiseCondition:
        raw_condition = request
        if not isinstance(raw_condition, dict) or set(raw_condition) != {
            "instruction", "source", "references", "reference_roles",
        }:
            raise ValueError("invalid pointwise condition fields")
        refs, roles = raw_condition["references"], raw_condition["reference_roles"]
        if not isinstance(refs, list) or not isinstance(roles, list) or len(refs) > 10:
            raise ValueError("references and roles must be lists with at most 10 references")
        return PointwiseCondition(
            instruction=raw_condition["instruction"],
            source=_image_from_wire(raw_condition["source"])
            if raw_condition["source"] is not None else None,
            references=tuple(_image_from_wire(ref) for ref in refs),
            reference_roles=tuple(roles),
        )

    def score_request(self, request: Any) -> dict[str, Any]:
        required = {"schema_version", "mode", "want_gradient", "condition", "target"}
        if not isinstance(request, dict) or set(request) != required:
            raise ValueError("pointwise request fields do not match strict schema")
        if (
            type(request["schema_version"]) is not int
            or request["schema_version"] != 1
            or type(request["want_gradient"]) is not bool
        ):
            raise ValueError("invalid schema version or gradient flag")
        condition = self._condition(request["condition"])
        target = _image_from_wire(request["target"]).requires_grad_(request["want_gradient"])
        with self.lock:
            result = self.scorer.score(
                condition, target, mode=request["mode"], differentiable=request["want_gradient"]
            )
            gradient = None
            if request["want_gradient"]:
                value = torch.autograd.grad(result.score, target, create_graph=False)[0]
                if not bool(torch.isfinite(value).all()):
                    raise RuntimeError("pointwise image gradient is nonfinite")
                if not bool(value.abs().max() > 0):
                    raise RuntimeError("pointwise image gradient is identically zero")
                gradient = tensor_to_wire(value)
            return {
                "schema_version": 1,
                "score": float(result.score.detach()),
                "expected_score": float(result.expected_score.detach()),
                "discrete_score": result.discrete_score,
                "score_probs": result.score_probs.detach().cpu().tolist(),
                "score_token_mass": float(result.score_token_mass.detach()),
                "json_text": result.json_text,
                "image_gradient": gradient,
                "metadata": {
                    **result.metadata,
                    **executor_attestation(self.pipeline_concurrency),
                    "request_sha256": payload_sha256(request),
                },
            }

    def batch_score_request(self, request: Any) -> dict[str, Any]:
        if not self.batch_enabled:
            raise ValueError("batched pointwise endpoint is disabled")
        required = {"schema_version", "mode", "want_gradient", "condition", "targets"}
        if not isinstance(request, dict) or set(request) != required:
            raise ValueError("batched pointwise request fields do not match strict schema")
        if request["schema_version"] != 2 or type(request["want_gradient"]) is not bool:
            raise ValueError("invalid batch schema version or gradient flag")
        targets_raw = request["targets"]
        if not isinstance(targets_raw, list) or len(targets_raw) != 6:
            raise ValueError("one formal reward batch requires exactly K=6 targets")
        condition = self._condition(request["condition"])
        targets = [_image_from_wire(value).requires_grad_(request["want_gradient"])
                   for value in targets_raw]
        with self.lock:
            def run_chunk(chunk_index, chunk):
                results = self.scorer.score_batch(
                    [condition] * len(chunk), chunk, mode=request["mode"],
                    differentiable=request["want_gradient"],
                )
                gradients = [None] * len(chunk)
                if request["want_gradient"]:
                    gradients = list(torch.autograd.grad(
                        sum(result.score for result in results), chunk,
                        create_graph=False, allow_unused=False,
                    ))
                responses = []
                start = chunk_index * self.microbatch_size
                for offset, (result, gradient) in enumerate(
                    zip(results, gradients, strict=True)
                ):
                    if gradient is not None and (
                        not bool(torch.isfinite(gradient).all()) or not bool(gradient.abs().max() > 0)
                    ):
                        raise RuntimeError("pointwise batched image gradient is invalid")
                    responses.append({
                        "schema_version": 2,
                        "score": float(result.score.detach()),
                        "expected_score": float(result.expected_score.detach()),
                        "discrete_score": result.discrete_score,
                        "score_probs": result.score_probs.detach().cpu().tolist(),
                        "score_token_mass": float(result.score_token_mass.detach()),
                        "json_text": result.json_text,
                        "image_gradient": tensor_to_wire(gradient) if gradient is not None else None,
                        "metadata": {
                            **result.metadata,
                            **executor_attestation(self.pipeline_concurrency),
                            "candidates_per_request": 6,
                            "batch_request_sha256": payload_sha256(request),
                            "batch_index": start + offset,
                            "candidate_microbatch_size": self.microbatch_size,
                        },
                    })
                return responses

            responses = execute_k6_chunks(
                targets,
                microbatch_size=self.microbatch_size,
                pipeline_concurrency=self.pipeline_concurrency,
                run_chunk=run_chunk,
                prepare=(lambda: self.scorer.prepare_prefix_cache(condition, targets[:2]))
                if self.pipeline_concurrency == 2 else None,
                cuda_devices=self.cuda_devices,
            )
        return {
            "schema_version": 2, "batch_request_sha256": payload_sha256(request),
            "candidate_count": len(targets), "results": responses,
        }

    def shard_score_request(self, request: Any) -> dict[str, Any]:
        if self.shard_index is None:
            raise ValueError("K2 shard endpoint is disabled")
        required = {
            "schema_version",
            "mode",
            "want_gradient",
            "condition",
            "targets",
            "shard_index",
            "global_indices",
            "logical_batch_sha256",
            "logical_target_sha256",
            "shard_topology_sha256",
        }
        expected_indices = SHARD_PARTITIONS[self.shard_index]
        if not isinstance(request, dict) or set(request) != required:
            raise ValueError("K2 shard request fields do not match strict schema")
        if (
            request["schema_version"] != 3
            or type(request["want_gradient"]) is not bool
            or request["shard_index"] != self.shard_index
            or request["global_indices"] != list(expected_indices)
            or request["shard_topology_sha256"] != shard_topology_sha256()
            or not isinstance(request["logical_batch_sha256"], str)
            or len(request["logical_batch_sha256"]) != 64
            or any(
                character not in "0123456789abcdef"
                for character in request["logical_batch_sha256"]
            )
            or not isinstance(request["targets"], list)
            or len(request["targets"]) != 2
            or not isinstance(request["logical_target_sha256"], list)
            or len(request["logical_target_sha256"]) != 6
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in request["logical_target_sha256"]
            )
        ):
            raise ValueError("K2 shard request topology/schema differs")
        if any(
            payload_sha256(wire) != request["logical_target_sha256"][global_index]
            for wire, global_index in zip(
                request["targets"], expected_indices, strict=True
            )
        ):
            raise ValueError("K2 shard target hashes differ from the logical manifest")
        logical_identity = {
            "schema_version": 3,
            "contract": SHARD_RPC_CONTRACT,
            "shard_topology_sha256": shard_topology_sha256(),
            "mode": request["mode"],
            "want_gradient": request["want_gradient"],
            "condition_sha256": payload_sha256(request["condition"]),
            "logical_target_sha256": request["logical_target_sha256"],
        }
        if payload_sha256(logical_identity) != request["logical_batch_sha256"]:
            raise ValueError("K2 shard logical request hash is invalid")
        condition = self._condition(request["condition"])
        targets = [
            _image_from_wire(value).requires_grad_(request["want_gradient"])
            for value in request["targets"]
        ]
        digest = payload_sha256(request)
        with self.lock:
            # The shard topology remains K2, but the scorer forwards are deliberately
            # singleton.  This matches the K6 reference service's microbatch=1 path and
            # removes batch-reduction drift before the normalized OPSD image gradient is
            # propagated through the VAE.
            results = []
            gradients: list[torch.Tensor | None] = []
            for target in targets:
                result = self.scorer.score_batch(
                    [condition],
                    [target],
                    mode=request["mode"],
                    differentiable=request["want_gradient"],
                )[0]
                gradient = None
                if request["want_gradient"]:
                    gradient = torch.autograd.grad(
                        result.score,
                        target,
                        create_graph=False,
                        allow_unused=False,
                    )[0]
                results.append(result)
                gradients.append(gradient)
            responses = []
            for offset, (global_index, result, gradient) in enumerate(
                zip(expected_indices, results, gradients, strict=True)
            ):
                if gradient is not None and (
                    not bool(torch.isfinite(gradient).all())
                    or not bool(gradient.abs().max() > 0)
                ):
                    raise RuntimeError("pointwise K2 shard image gradient is invalid")
                responses.append(
                    {
                        "schema_version": 3,
                        "score": float(result.score.detach()),
                        "expected_score": float(result.expected_score.detach()),
                        "discrete_score": result.discrete_score,
                        "score_probs": result.score_probs.detach().cpu().tolist(),
                        "score_token_mass": float(result.score_token_mass.detach()),
                        "json_text": result.json_text,
                        "image_gradient": (
                            tensor_to_wire(gradient) if gradient is not None else None
                        ),
                        "metadata": {
                            **result.metadata,
                            **executor_attestation(1),
                            "candidates_per_request": 2,
                            "logical_candidates_per_condition": 6,
                            "candidate_microbatch_size": self.microbatch_size,
                            "shard_request_sha256": digest,
                            "logical_batch_sha256": request["logical_batch_sha256"],
                            "shard_topology_sha256": shard_topology_sha256(),
                            "shard_rpc_contract": SHARD_RPC_CONTRACT,
                            "shard_index": self.shard_index,
                            "shard_offset": offset,
                            "global_index": global_index,
                        },
                    }
                )
        return {
            "schema_version": 3,
            "shard_request_sha256": digest,
            "logical_batch_sha256": request["logical_batch_sha256"],
            "shard_topology_sha256": shard_topology_sha256(),
            "shard_index": self.shard_index,
            "global_indices": list(expected_indices),
            "candidate_count": 2,
            "results": responses,
        }


def make_handler(service: PointwiseRewardService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _reply_error(self, status: int, error: Exception) -> None:
            # Only stack locations, never frame locals, request repr, source
            # snippets, image tensors, or base64 payloads. Preserve causal types
            # and sanitized messages so a real 500 is diagnosable without guessing.
            chain, current, seen = [], error, set()
            while current is not None and id(current) not in seen and len(chain) < 8:
                seen.add(id(current))
                frames = [
                    {"file": frame.f_code.co_filename, "line": line, "function": frame.f_code.co_name}
                    for frame, line in traceback.walk_tb(current.__traceback__)
                ]
                chain.append({
                    "type": type(current).__name__,
                    "message": safe_error_message(str(current)),
                    "traceback": frames[-64:],
                })
                current = current.__cause__ or (
                    None if current.__suppress_context__ else current.__context__
                )
            print(
                json.dumps({"event": "pointwise_reward_error", "http_status": status, "exceptions": chain}),
                file=sys.stderr,
                flush=True,
            )
            self._reply(status, {"error": safe_error_message(str(error)), "type": type(error).__name__})

        def _reply(self, status: int, data: dict[str, Any]) -> None:
            payload = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(200, service.health())
                return
            if self.path == "/resources":
                try:
                    self._reply(200, service.resources())
                except Exception as error:  # noqa: BLE001 -- read-only diagnostics fail closed
                    self._reply_error(500, error)
                return
            else:
                self._reply(404, {"error": "unknown endpoint"})
                return

        def do_POST(self) -> None:
            if self.path not in {"/score", "/score-batch", "/score-shard"}:
                self._reply(404, {"error": "unknown endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError("invalid request byte count")
                body = json.loads(self.rfile.read(length))
                result = (
                    service.shard_score_request(body)
                    if self.path == "/score-shard"
                    else service.batch_score_request(body)
                    if self.path == "/score-batch"
                    else service.score_request(body)
                )
                self._reply(200, result)
            except (ValueError, TypeError, KeyError) as error:
                self._reply_error(400, error)
            except Exception as error:  # noqa: BLE001 -- unexpected scorer faults also fail closed
                self._reply_error(500, error)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--cache-dir")
    parser.add_argument("--snapshot-dir", "--model-path", dest="snapshot_dir")
    parser.add_argument("--rubric-path", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--compute-dtype",
        choices=(
            "bfloat16", "float32", "float32_tf32", "bfloat16_fp32_head",
            "float16_fp32_head",
            "float16_llm_fp32_vision_head",
            "float16_vision_fp32_llm_head",
        ),
        default="bfloat16",
    )
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--min-score-token-mass", type=float, default=1e-4)
    parser.add_argument("--candidate-microbatch-size", type=int, default=2)
    parser.add_argument("--enable-batch-rpc", action="store_true")
    parser.add_argument("--enable-shard-rpc", action="store_true")
    parser.add_argument("--shard-index", type=int, choices=(0, 1, 2))
    parser.add_argument("--enable-prefix-kv-cache", action="store_true")
    parser.add_argument(
        "--checkpoint-policy",
        choices=(
            "all", "language_only", "vision_prefix_25_language_all",
            "vision_prefix_35_language_all",
        ),
        default="all",
    )
    parser.add_argument("--pipeline-concurrency", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    rubric_text = load_rubric(args.rubric_path)
    if args.enable_batch_rpc and args.enable_shard_rpc:
        raise ValueError("K6 batch and K2 shard endpoints are mutually exclusive")
    if args.enable_shard_rpc is not (args.shard_index is not None):
        raise ValueError("K2 shard RPC requires exactly one explicit shard index")
    if args.enable_shard_rpc and (
        args.candidate_microbatch_size != SHARD_CANDIDATE_MICROBATCH_SIZE
        or args.pipeline_concurrency != 1
        or args.compute_dtype != "float32"
        or not args.enable_prefix_kv_cache
    ):
        raise ValueError("K2 shard RPC requires serial full-FP32 prefix-KV singleton scoring")
    if args.enable_prefix_kv_cache and args.compute_dtype not in {
        "float32",
        "float16_vision_fp32_llm_head",
    }:
        raise ValueError("causal prefix KV cache requires an FP32 language scorer")
    if args.pipeline_concurrency == 2 and (
        not args.enable_batch_rpc
        or not args.enable_prefix_kv_cache
        or args.compute_dtype != "float32"
        or args.candidate_microbatch_size != 2
    ):
        raise ValueError(
            "pipeline concurrency 2 requires batch RPC, full FP32 prefix-KV, and microbatch 2"
        )
    if args.preflight_only:
        result = InternVLPointwiseScorer.preflight(
            devices=tuple(int(device) for device in args.devices.split(",")),
            cache_dir=args.cache_dir,
            snapshot_dir=args.snapshot_dir,
            local_files_only=not args.allow_download,
            max_context_tokens=args.max_context_tokens,
            compute_dtype=args.compute_dtype,
            enable_prefix_kv_cache=args.enable_prefix_kv_cache,
            checkpoint_policy=args.checkpoint_policy,
            rubric_text=rubric_text,
        )
        result.update(executor_attestation(args.pipeline_concurrency))
        if args.enable_shard_rpc:
            result.update(
                candidates_per_request=2,
                true_batch_rpc=True,
                candidate_microbatch_size=args.candidate_microbatch_size,
                shard_rpc=True,
                shard_rpc_contract=SHARD_RPC_CONTRACT,
                shard_topology_sha256=shard_topology_sha256(),
                shard_index=args.shard_index,
                shard_global_indices=list(SHARD_PARTITIONS[args.shard_index]),
            )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return
    scorer = InternVLPointwiseScorer.from_pretrained(
        devices=tuple(int(device) for device in args.devices.split(",")),
        cache_dir=args.cache_dir,
        snapshot_dir=args.snapshot_dir,
        local_files_only=not args.allow_download,
        max_context_tokens=args.max_context_tokens,
        min_score_token_mass=args.min_score_token_mass,
        compute_dtype=args.compute_dtype,
        enable_prefix_kv_cache=args.enable_prefix_kv_cache,
        checkpoint_policy=args.checkpoint_policy,
        rubric_text=rubric_text,
    )
    devices = tuple(int(device) for device in args.devices.split(","))
    service = (
        PointwiseRewardService(
            scorer, microbatch_size=args.candidate_microbatch_size, batch_enabled=True,
            pipeline_concurrency=args.pipeline_concurrency, cuda_devices=devices,
        )
        if args.enable_batch_rpc
        else PointwiseRewardService(
            scorer,
            microbatch_size=args.candidate_microbatch_size,
            cuda_devices=devices,
            shard_index=args.shard_index,
        )
        if args.enable_shard_rpc
        else PointwiseRewardService(scorer)
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    server.serve_forever()


if __name__ == "__main__":
    main()
