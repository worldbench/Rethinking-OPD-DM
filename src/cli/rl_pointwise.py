"""Explicit entry point for independent-candidate NFT/OPSD/ReFL experiments."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

from src.cli.rl import apply_run_contract
from src.rl.checkpoint import assert_state_equivalent
from src.rl.config import POINTWISE_REWARD_PROTOCOL, load_rl_config
from src.rl.pointwise_batch_executor import executor_attestation
from src.rl.pointwise_reward import PREFIX_KV_CACHE_CONTRACT, PROTOCOL_SHA256
from src.rl.pointwise_runner import PointwiseRLRunner, _reward_shard_endpoints
from src.rl.pointwise_transport import (
    SHARD_CANDIDATE_MICROBATCH_SIZE,
    SHARD_PARTITIONS,
    SHARD_RPC_CONTRACT,
    PointwiseRewardClient,
    PointwiseRewardShardCoordinator,
    shard_topology_sha256,
)
from src.rl.runner import validate_rl_inputs
from src.rl.vae_execution import configure_vae_execution


def validate_pointwise_service(config) -> dict:
    raw = getattr(config, "raw", {})
    sharded = raw.get("reward_sharding") == SHARD_RPC_CONTRACT
    shard_endpoints = _reward_shard_endpoints(config) if sharded else ()
    client = (
        PointwiseRewardShardCoordinator(
            shard_endpoints,
            config.output_dir / "unused-shard-validation",
        )
        if sharded
        else PointwiseRewardClient(
            config.reward_endpoint, config.output_dir / "unused.jsonl"
        )
    )
    health = client.health()
    expected = {
        "model": config.reward_model,
        "model_revision": config.reward_model_revision,
        "rubric_sha256": config.reward_prompt_sha256,
        "protocol_sha256": getattr(config, "reward_protocol_sha256", PROTOCOL_SHA256),
        "implementation_sha256": hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "rl/pointwise_reward.py").read_bytes()
        )
        .hexdigest(),
        "tile_size": 448,
        "max_context_tokens": 8192,
        "min_score_token_mass": 1e-4,
        # The config hash pins precision; never silently adopt the service's mode.
        "weight_dtype": "torch.bfloat16",
        "requested_compute_dtype": config.reward_compute_dtype,
    }
    if config.reward_compute_dtype == "bfloat16_fp32_head":
        expected.update({
            "weight_dtype": "mixed",
            "body_weight_dtype": "torch.bfloat16",
            "head_weight_dtype": "torch.float32",
            "logits_dtype": "torch.float32",
            "score_compute_dtype": "torch.float32",
            "precision_contract": "bf16-body-fp32-full-vocab-head-v1",
            "tf32_matmul_allowed": False,
            "tf32_cudnn_allowed": False,
            "float32_matmul_precision": "highest",
            "nvidia_tf32_override": "0",
        })
    elif config.reward_compute_dtype in {"float32", "float32_tf32"}:
        # Explicitly authorized 2026-08-31: matched full-FP32 reward for all three arms.
        tf32 = config.reward_compute_dtype == "float32_tf32"
        expected.update({
            "weight_dtype": "torch.float32",
            "body_weight_dtype": "torch.float32",
            "head_weight_dtype": "torch.float32",
            "logits_dtype": "torch.float32",
            "score_compute_dtype": "torch.float32",
            "precision_contract": (
                "fp32-weights-tf32-matmul-v1" if tf32 else "uniform-float32-v1"
            ),
            "tf32_matmul_allowed": tf32,
            "tf32_cudnn_allowed": tf32,
            "float32_matmul_precision": "high" if tf32 else "highest",
            "nvidia_tf32_override": "1" if tf32 else "0",
        })
    elif config.reward_compute_dtype != "bfloat16":
        raise RuntimeError("unapproved pointwise policy reward precision")
    if any(health.get(key) != value for key, value in expected.items()):
        raise RuntimeError("pointwise service model/revision/rubric attestation mismatch")
    batched = raw.get("reward_batching") is True
    prefix_cache = raw.get("reward_prefix_kv_cache") is True
    pipeline_concurrency = int(raw.get("reward_pipeline_concurrency", 1))
    checkpoint_policy = raw.get("reward_eval_checkpoint_policy")
    if pipeline_concurrency == 2 and (
        not batched or not prefix_cache or config.reward_compute_dtype != "float32"
    ):
        raise RuntimeError(
            "reward pipeline concurrency 2 requires batched full-FP32 prefix-KV scoring"
        )
    expected.update(
        {
            "causal_prefix_kv_cache_enabled": prefix_cache,
            "causal_prefix_kv_cache_contract": (
                PREFIX_KV_CACHE_CONTRACT if prefix_cache else "disabled"
            ),
            "causal_prefix_kv_cache_max_conditions": 1,
            **executor_attestation(pipeline_concurrency),
        }
    )
    if sharded:
        expected.update(
            {
                "distributed_shard_rpc": True,
                "shard_rpc_contract": SHARD_RPC_CONTRACT,
                "shard_topology_sha256": shard_topology_sha256(),
                "shard_count": 3,
                "shard_partitions": [list(value) for value in SHARD_PARTITIONS],
                "replica_endpoints": list(shard_endpoints),
                "physical_requests_per_logical": 3,
            }
        )
    if any(health.get(key) != value for key, value in expected.items()):
        raise RuntimeError("pointwise service cache/executor attestation mismatch")
    if checkpoint_policy is not None and (
        health.get("eval_checkpoint_policy") != checkpoint_policy
        or not isinstance(health.get("eval_checkpoint_language_layers"), int)
        or health.get("eval_checkpoint_language_layers", 0) < 1
        or not isinstance(health.get("eval_checkpoint_vision_layers"), int)
        or (
            checkpoint_policy == "language_only"
            and health.get("eval_checkpoint_vision_layers") != 0
        )
        or (
            checkpoint_policy == "all"
            and health.get("eval_checkpoint_vision_layers", 0) < 1
        )
    ):
        raise RuntimeError("pointwise service checkpoint policy attestation mismatch")
    # The reward transport is physically K=6 even when official OPSD builds one
    # logical K=24 group from four rank-synchronous K=6 waves.
    expected_candidates = min(config.candidates_per_condition, 6) if batched else 1
    if (
        health.get("candidates_per_request") != expected_candidates
        or (
            batched
            and health.get("candidate_microbatch_size")
            not in ((SHARD_CANDIDATE_MICROBATCH_SIZE,) if sharded else (1, 2, 3, 6))
        )
        or (batched and health.get("true_batch_rpc") is not True)
        or health.get("gradient_rpc") is not True
    ):
        raise RuntimeError("service does not attest microbatched differentiable candidate scoring")
    if not health.get("model_parameters_frozen") or health.get("model_training"):
        raise RuntimeError("reward must be frozen and in eval mode")
    return health


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "run", "export"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-files", action="store_true")
    parser.add_argument("--max-conditions", type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--resume-from")
    parser.add_argument("--require-save-resume", action="store_true")
    parser.add_argument("--probe-count", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output")
    args = parser.parse_args()
    config = load_rl_config(args.config)
    vae_dtype, vae_execution = configure_vae_execution(config.vae_execution_mode)
    if config.reward_protocol != POINTWISE_REWARD_PROTOCOL:
        raise ValueError("pointwise CLI refuses historical candidate-grid protocols")
    validate_rl_inputs(config, require_files=args.check_files or args.command != "validate")
    if args.command == "validate":
        print(
            json.dumps(
                {
                    "valid": True,
                    "algorithm": config.algorithm,
                    "readout": config.reward_readout,
                    "sha256": config.sha256,
                }
            )
        )
        return
    if args.command == "run":
        apply_run_contract(args, config)
        attestation = validate_pointwise_service(config)
        if (
            not args.resume_from
            and config.output_dir.exists()
            and any(config.output_dir.glob("*.pt"))
        ):
            raise ValueError("fresh run refuses an output directory containing checkpoints")
    runner = PointwiseRLRunner(
        config,
        max_conditions=args.max_conditions,
        vae_dtype=vae_dtype,
        vae_execution=vae_execution,
    )
    if args.command == "export":
        if not args.checkpoint or not args.output:
            raise ValueError("export requires --checkpoint and --output")
        runner.resume(args.checkpoint, recover_artifacts=False)
        runner.export_teacher_bundle(args.checkpoint, args.output)
        return
    if runner.accelerator.is_main_process:
        (config.output_dir / "REWARD_SERVICE.json").write_text(
            json.dumps(attestation, indent=2, sort_keys=True) + "\n"
        )
    if args.resume_from:
        runner.resume(args.resume_from)
    runner.run(max_updates=args.max_updates)
    if args.require_save_resume:
        checkpoint = config.output_dir / "post-rl.pt"
        expected = runner.state_dict()
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        resumed = PointwiseRLRunner(
            config,
            max_conditions=args.max_conditions,
            vae_dtype=vae_dtype,
            vae_execution=vae_execution,
        )
        resumed.resume(checkpoint, recover_artifacts=False)
        assert_state_equivalent(expected, resumed.state_dict())
        samples = resumed.render_pre_post_probe(
            config.output_dir / "pre-rl.pt",
            checkpoint,
            count=args.probe_count,
        )
        if resumed.accelerator.is_main_process:
            report_path = config.output_dir / "RUN_REPORT.json"
            report = json.loads(report_path.read_text())
            report.update(
                {
                    "save_resume_equivalent": True,
                    "pre_post_samples": str(samples),
                    "candidate_collage": False,
                    "quality_improvement_verified": False,
                    "formal_evaluation_complete": False,
                }
            )
            temporary = report_path.with_suffix(".json.partial")
            temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            temporary.replace(report_path)


if __name__ == "__main__":
    main()
