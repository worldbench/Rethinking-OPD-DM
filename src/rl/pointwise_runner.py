"""Conditioned NFT/OPSD/ReFL with one candidate per reward-model input."""

from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from src.data.manifest import file_sha256
from src.rl.artifact_commit import (
    capture_artifact_commit,
    checkpoint_artifact_binding,
    recover_artifacts_to_commit,
    validate_artifact_commit,
)
from src.rl.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint_atomic,
)
from src.rl.config import POINTWISE_REWARD_PROTOCOL
from src.rl.opsd import OPSDConfig, build_opsd_targets, opsd_loss, select_query_index
from src.rl.pointwise_batch_executor import executor_attestation
from src.rl.pointwise_reward import PREFIX_KV_CACHE_CONTRACT, _validate_text
from src.rl.pointwise_transport import (
    SHARD_CANDIDATE_MICROBATCH_SIZE,
    SHARD_PARTITIONS,
    SHARD_RPC_CONTRACT,
    PointwiseRewardClient,
    PointwiseRewardShardCoordinator,
    payload_sha256,
    shard_topology_sha256,
    tensor_from_wire,
    tensor_to_wire,
)
from src.rl.refl import ReFLConfig, choose_late_index, late_seed, refl_hinge_surrogate
from src.rl.reward_monitor import MonitorSettings, advance_monitor
from src.rl.runner import (
    DiffusionNFTRunner,
    TeacherBackboneAdapter,
    _canonical_sha256,
    _condition_id,
)
from src.rl.vae_execution import (
    attest_runtime_vae_execution,
    configure_vae_execution,
    mode_dtype,
    validate_vae_execution,
)
from src.teacher.images import decode_release_image

REWARD_CLUSTER_ENDPOINTS_ENV = "RETHINKOPD_REWARD_SHARD_ENDPOINTS_JSON"
DATASET_IMAGE_SLOT = re.compile(r"<image\s+([1-9][0-9]*)\s*>", re.IGNORECASE)
DATASET_IMAGE_TOKEN = re.compile(r"<image_token>", re.IGNORECASE)


def _reward_instruction(value: Any) -> str:
    """Translate audited dataset image markers without changing the policy prompt.

    Some native MI2I corpora use ``<image N>`` as human-readable references to
    their ordered input images. InternVL reserves the ``<image`` namespace for
    model-generated visual slots, so forwarding those bytes as task text is both
    unsafe and rejected by the reward contract. The reward request already sends
    each input image and its role separately; retain the relation as plain text.
    """

    instruction = DATASET_IMAGE_SLOT.sub(
        lambda match: f"[reference image {match.group(1)}]", str(value)
    )
    instruction = DATASET_IMAGE_TOKEN.sub("[reference image]", instruction)
    _validate_text(instruction, "instruction")
    return instruction


def _reward_shard_endpoints(config) -> tuple[str, str, str]:
    """Resolve an attested live topology without changing checkpoint config identity."""

    configured = tuple(
        getattr(config, "reward_shard_endpoints", ())
        or config.raw.get("reward_shard_endpoints", ())
    )
    override = os.environ.get(REWARD_CLUSTER_ENDPOINTS_ENV)
    if override is None:
        return configured
    run_id = os.environ.get("RETHINKOPD_REWARD_CLUSTER_RUN_ID")
    contract_sha256 = os.environ.get("RETHINKOPD_REWARD_CLUSTER_CONTRACT_SHA256")
    if (
        not run_id
        or not isinstance(contract_sha256, str)
        or len(contract_sha256) != 64
        or any(character not in "0123456789abcdef" for character in contract_sha256)
    ):
        raise RuntimeError("live reward endpoint override lacks its cluster identity")
    try:
        endpoints = json.loads(override)
    except json.JSONDecodeError as error:
        raise ValueError("live reward endpoints are not valid JSON") from error
    if (
        config.raw.get("reward_sharding") != SHARD_RPC_CONTRACT
        or not isinstance(endpoints, list)
        or len(endpoints) != 3
        or any(not isinstance(value, str) or not value.startswith("http://") for value in endpoints)
        or len(set(endpoints)) != 3
    ):
        raise ValueError("live reward topology requires three distinct HTTP endpoints")
    return tuple(endpoints)


def _primary_reward_endpoint(config) -> str:
    """Use live shard zero for fixed monitoring in a relocated formal cluster."""

    if config.raw.get("reward_sharding") == SHARD_RPC_CONTRACT:
        return _reward_shard_endpoints(config)[0]
    return config.reward_endpoint


def decode_reward_tensor(vae, latent: Tensor) -> Tensor:
    """Same VAE shift/scale as inference, without PIL/uint8/autograd detachment."""
    shift = getattr(vae.config, "shift_factor", 0.0) or 0.0
    value = latent.to(vae.dtype) / vae.config.scaling_factor + shift
    decoded = vae.decode(value, return_dict=False)[0]
    return (decoded.float() / 2 + 0.5).clamp(0, 1)


def load_exact_reward_vae(pretrained_model, *, dtype, device, loader=None):
    """Load decoder weights directly at the contracted dtype; never upcast BF16 weights."""

    if loader is None:
        from diffusers import AutoencoderKL

        loader = AutoencoderKL.from_pretrained
    vae = (
        loader(
            pretrained_model,
            subfolder="vae",
            torch_dtype=dtype,
            local_files_only=True,
        )
        .to(device)
        .eval()
    )
    vae.requires_grad_(False)
    floating = [
        value.dtype
        for value in (*tuple(vae.parameters()), *tuple(vae.buffers()))
        if value.is_floating_point()
    ]
    if not floating or any(value != dtype for value in floating):
        raise RuntimeError("formal VAE parameters/buffers differ from configured dtype")
    return vae


def pointwise_condition(row: dict[str, Any], teacher_config, resolution: int) -> dict[str, Any]:
    # Judge evidence has an independent per-image budget, not the policy's shared
    # condition-pixel budget. Increasing reference count must not shrink every reference.
    def image_wire(value):
        image = decode_release_image(value).convert("RGB")
        tensor = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255
        height, width = tensor.shape[-2:]
        if max(height, width) > resolution:
            scale = resolution / max(height, width)
            tensor = (
                F.interpolate(
                    tensor.unsqueeze(0),
                    size=(max(1, round(height * scale)), max(1, round(width * scale))),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                .squeeze(0)
                .clamp(0, 1)
            )
        return tensor_to_wire(tensor)

    mode = str(row["input_mode"]).lower()
    if mode == "t2i":
        if row.get("source_image") is not None or row.get("reference_images"):
            raise ValueError("T2I reward accepts a prompt and target only")
        return {
            "instruction": _reward_instruction(row["prompt"]),
            "source": None,
            "references": [],
            "reference_roles": [],
        }
    if mode == "i2i":
        if row.get("source_image") is None:
            raise ValueError("I2I reward requires exactly one source image")
        return {
            "instruction": _reward_instruction(row["prompt"]),
            "source": image_wire(row["source_image"]),
            "references": [],
            "reference_roles": [],
        }
    if mode != "mi2i":
        raise ValueError("pointwise reward requires t2i, i2i, or mi2i input mode")
    references = list(row.get("reference_images") or ())
    if not 2 <= len(references) <= min(10, teacher_config.max_references):
        raise ValueError("MI2I reward requires a variable number of at least two references")
    raw_roles = list(row.get("reference_roles") or ())
    if len(raw_roles) > len(references):
        raise ValueError("MI2I reference role/image mismatch")
    roles = [
        (str(raw_roles[i]).strip() or "reference")
        if i < len(raw_roles) and raw_roles[i]
        else "reference"
        for i in range(len(references))
    ]
    return {
        "instruction": _reward_instruction(row["prompt"]),
        "source": None,
        "references": [image_wire(value) for value in references],
        "reference_roles": roles,
    }


class PointwiseBackboneAdapter(TeacherBackboneAdapter):
    """Capture one actual solver query; never construct OPSD states by forward noising."""

    def predict_query_velocity(self, state, row, clean, noisy, timesteps) -> Tensor:
        """Fit SD3.5's live solver query with the rollout's exact forward packing.

        The established BF16 conditioned sampler keeps its two-item CFG packing.
        Public DiffusionOPSD is different: at guidance=1 its upstream pipeline and
        fitting block both run one conditional item, with a LongTensor timestep
        built from sigma*1000. The public-FP16 path must not inherit the local BF16
        packing. NFT's predict_velocity is unchanged; Z-Image still delegates.
        """
        if self.config.backbone != "sd35":
            return super().predict_velocity(state, row, clean, noisy, timesteps)
        if noisy.shape[0] != 1 or timesteps.numel() != 1:
            raise ValueError("native OPSD query requires one target and one timestep")
        # Reuse the existing shared source/reference VAE and role/prompt packer.
        packed = self._pack(row, clean, noisy)
        prompts = packed.prompt_variants or (packed.prompt,) * 3
        context = contextlib.nullcontext() if state == "current" else torch.no_grad()
        public_sampling = bool(getattr(self.generator, "public_sd35_sampling", False))
        use_cfg = (
            self.generator.config.inference_guidance_scale > 1.0
            if public_sampling
            else True
        )
        with self.model_state(state), context:
            with torch.no_grad():
                positive, negative, pooled, negative_pooled = self.generator.pipe.encode_prompt(
                    prompt=[prompts[0]],
                    prompt_2=[prompts[1]],
                    prompt_3=[prompts[2]],
                    negative_prompt=[""],
                    negative_prompt_2=[""],
                    negative_prompt_3=[""],
                    device=self.accelerator.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=use_cfg,
                    max_sequence_length=self.teacher_config.max_sequence_length,
                )
            dtype = self.generator.weight_dtype
            forward_batch = 2 if use_cfg else 1
            encoder_hidden_states = (
                torch.cat([negative, positive]) if use_cfg else positive
            )
            pooled_projections = (
                torch.cat([negative_pooled, pooled]) if use_cfg else pooled
            )
            kwargs = {
                "hidden_states": packed.noisy_target.to(dtype).repeat(
                    forward_batch, 1, 1, 1
                ),
                "timestep": timesteps.reshape(1).expand(forward_batch),
                "encoder_hidden_states": encoder_hidden_states.to(dtype),
                "pooled_projections": pooled_projections.to(dtype),
                "return_dict": False,
            }
            if packed.condition_latents:
                kwargs["condition_latents"] = tuple(
                    value.repeat(forward_batch, 1, 1, 1)
                    for value in packed.condition_latents
                )
            with self.policy_compute_context():
                prediction = self.transformer(**kwargs)[0].float()
            if not use_cfg:
                return prediction
            unconditional, conditional = prediction.chunk(2)
            return unconditional + self.generator.config.inference_guidance_scale * (
                conditional - unconditional
            )

    @torch.no_grad()
    def sample_clean(self, row, seed: int, *, state: str = "old") -> Tensor:
        self.last_query = None
        if self.config.algorithm == "refl" and state == "current":
            settings = self.config.raw["refl"]
            selected = choose_late_index(
                self.config.sampler_steps,
                float(settings["late_fraction"]),
                late_seed(seed),
            )
            with self.model_state("current"), self.policy_compute_context():
                prefix = self.generator.sample_clean_latents(
                    row,
                    seed=seed,
                    solver=getattr(self.config, "sampler_solver", "flow"),
                    stop_before_index=selected,
                ).detach()
            schedule = self.generator.pipe.scheduler
            timestep = schedule.timesteps[selected].detach().clone().reshape(1)
            sigma = schedule.sigmas[selected].detach().float().clone().reshape(1)
            velocity = self.predict_query_velocity(
                "current", row, prefix, prefix, timestep
            ).detach()
            sigma_view = sigma.to(prefix).reshape(1, *([1] * (prefix.ndim - 1)))
            predicted_clean = prefix.float() - sigma_view.float() * velocity.float()
            self.last_refl_query = {
                "latents": prefix,
                "velocity": velocity,
                "predicted_clean": predicted_clean.detach(),
                "timestep": timestep,
                "sigma": sigma,
                "index": selected,
                "seed": seed,
                "late_seed": late_seed(seed),
                "condition_id": _condition_id(row, 0),
                "prefix_forwards": selected,
                "suffix_forwards_skipped": self.config.sampler_steps - selected - 1,
            }
            return predicted_clean.detach()
        if self.config.algorithm != "opsd" or state != "old":
            return super().sample_clean(row, seed, state=state)

        def observe(index, timestep, sigma, latents, velocity):
            schedule = self.generator.pipe.scheduler
            selected = select_query_index(
                schedule.sigmas,
                num_states=len(schedule.timesteps),
                query_sigma=float(self.config.raw["opsd"]["query_sigma"]),
            )
            if index == selected:
                self.last_query = {
                    "latents": latents.detach().clone(),
                    "velocity": velocity.detach().clone(),
                    "timestep": timestep.detach().clone().reshape(1),
                    "sigma": sigma.detach().clone().reshape(1),
                    "index": index,
                    "seed": seed,
                    "condition_id": _condition_id(row, 0),
                }

        with self.model_state(state):
            clean = self.generator.sample_clean_latents(
                row,
                seed=seed,
                step_observer=observe,
                solver=getattr(self.config, "sampler_solver", "flow"),
            ).detach()
        if self.last_query is None:
            raise RuntimeError("OPSD rollout did not expose its requested live solver query")
        return clean


class PointwiseRLRunner(DiffusionNFTRunner):
    def __init__(
        self,
        config,
        *,
        max_conditions=None,
        vae_dtype=None,
        vae_execution=None,
    ):
        if config.reward_protocol != POINTWISE_REWARD_PROTOCOL:
            raise ValueError("pointwise runner refuses legacy group-grid checkpoints/configs")
        expected_dtype = mode_dtype(config.vae_execution_mode)
        if vae_dtype is None and vae_execution is None:
            vae_dtype, vae_execution = configure_vae_execution(config.vae_execution_mode)
        if vae_dtype is None or vae_dtype != expected_dtype:
            raise ValueError("pointwise runner requires the pre-CUDA VAE dtype contract")
        self.vae_execution = validate_vae_execution(
            vae_execution, expected_mode=config.vae_execution_mode
        )
        super().__init__(config, max_conditions=max_conditions)
        generator = self.adapter.generator
        old_vae = generator.vae
        vae = load_exact_reward_vae(
            generator.config.pretrained_model,
            dtype=expected_dtype,
            device=self.accelerator.device,
        )
        generator.vae = vae
        generator.pipe.vae = vae
        del old_vae
        latent_channels = int(getattr(vae.config, "latent_channels", 16))
        with torch.inference_mode():
            probe = torch.zeros(
                (1, latent_channels, 8, 8),
                device=self.accelerator.device,
                dtype=torch.float32,
            )
            observed = decode_reward_tensor(vae, probe)
        if str(observed.dtype) != self.vae_execution["observed_decoder_output_dtype"]:
            raise RuntimeError("formal VAE decoder output dtype differs from contract")
        del observed, probe

    def _attest_vae_execution(self) -> dict[str, Any]:
        return attest_runtime_vae_execution(
            self.vae_execution,
            self.adapter.generator.vae,
            observed_output_dtype="torch.float32",
        )

    def _make_adapter(self):
        return PointwiseBackboneAdapter(self.config, self.accelerator)

    def _make_reward_client(self):
        rank = self.accelerator.process_index
        raw = getattr(self.config, "raw", {})
        sharded = raw.get("reward_sharding") == SHARD_RPC_CONTRACT
        if sharded:
            client = PointwiseRewardShardCoordinator(
                _reward_shard_endpoints(self.config),
                self.config.output_dir / f"pointwise-shards-rank{rank}",
            )
        else:
            client = PointwiseRewardClient(
                self.config.reward_endpoint,
                self.config.output_dir / f"pointwise-requests-rank{rank}.jsonl",
            )
            client.attestation = client.health()
        batching = raw.get("reward_batching") is True
        prefix_cache = raw.get("reward_prefix_kv_cache") is True
        pipeline_concurrency = int(raw.get("reward_pipeline_concurrency", 1))
        checkpoint_policy = raw.get("reward_eval_checkpoint_policy")
        if pipeline_concurrency == 2 and (
            not batching or not prefix_cache or self.config.reward_compute_dtype != "float32"
        ):
            raise RuntimeError(
                "reward pipeline concurrency 2 requires batched full-FP32 prefix-KV scoring"
            )
        expected = {
            "model": self.config.reward_model,
            "model_revision": self.config.reward_model_revision,
            "rubric_sha256": self.config.reward_prompt_sha256,
            "protocol_sha256": self.config.reward_protocol_sha256,
            "candidates_per_request": 6 if batching else 1,
            "model_parameters_frozen": True,
            "model_training": False,
            "causal_prefix_kv_cache_enabled": prefix_cache,
            "causal_prefix_kv_cache_contract": (
                PREFIX_KV_CACHE_CONTRACT if prefix_cache else "disabled"
            ),
            "causal_prefix_kv_cache_max_conditions": 1,
            **executor_attestation(pipeline_concurrency),
        }
        if batching:
            expected.update(
                {
                    "true_batch_rpc": True,
                    "candidate_microbatch_size": (
                        SHARD_CANDIDATE_MICROBATCH_SIZE
                        if sharded
                        else int(raw.get("reward_candidate_microbatch_size", 2))
                    ),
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
                    "physical_requests_per_logical": 3,
                }
            )
        if checkpoint_policy is not None:
            expected["eval_checkpoint_policy"] = checkpoint_policy
        if any(client.attestation.get(key) != value for key, value in expected.items()):
            raise RuntimeError("pointwise runner reward service contract mismatch")
        if checkpoint_policy is not None and (
            not isinstance(client.attestation.get("eval_checkpoint_language_layers"), int)
            or client.attestation.get("eval_checkpoint_language_layers", 0) < 1
            or not isinstance(client.attestation.get("eval_checkpoint_vision_layers"), int)
            or (
                checkpoint_policy == "language_only"
                and client.attestation.get("eval_checkpoint_vision_layers") != 0
            )
            or (
                checkpoint_policy == "all"
                and client.attestation.get("eval_checkpoint_vision_layers", 0) < 1
            )
        ):
            raise RuntimeError("pointwise runner checkpoint policy contract mismatch")
        return client

    @torch.no_grad()
    def _candidate_for_reward(self, clean: Tensor) -> Tensor:
        return decode_reward_tensor(self.adapter.generator.vae, clean).squeeze(0)

    def _skip_zero_std(self) -> bool:
        # OPSD targets still carry local gradient information with tied endpoint scores.
        return self.config.algorithm == "nft"

    def _capture_deferred_directional_state(self):
        query = self.adapter.last_query
        if not isinstance(query, dict):
            raise TypeError("OPSD global-std collection lost its live solver query")
        return {
            "query": {
                key: value.detach().clone() if isinstance(value, Tensor) else value
                for key, value in query.items()
            },
            "condition": copy.deepcopy(self.active_condition),
        }

    def _restore_deferred_directional_state(self, state) -> None:
        if not isinstance(state, dict) or not isinstance(state.get("query"), dict):
            raise TypeError("invalid deferred OPSD group state")
        self.adapter.last_query = state["query"]
        self.active_condition = state["condition"]

    def _collect_failure(self, local_error: str | None) -> None:
        errors: list[Any] = [None] * self.accelerator.num_processes
        torch.distributed.all_gather_object(errors, local_error)
        if any(error is not None for error in errors):
            raise RuntimeError(f"pointwise distributed operation failed: {errors}")

    def _opsd_stage(self, operation):
        """Do not let one rank enter the next RPC/backward after another fails."""
        result, error = None, None
        try:
            result = operation()
        except Exception as exception:  # noqa: BLE001 -- propagate local failures to all ranks
            error = f"{type(exception).__name__}: {exception}"
        self._collect_failure(error)
        return result

    def _reward_batching_enabled(self) -> bool:
        return getattr(getattr(self, "config", None), "raw", {}).get("reward_batching") is True

    def _batch_reward_call(
        self, condition: dict[str, Any], local_target: Tensor, *, mode: str, want_gradient: bool
    ) -> dict[str, Any]:
        """Collect K=6 rank-local targets, issue one true-batch RPC, scatter responses."""
        world = self.accelerator.num_processes
        if world != 6 or self.config.candidates_per_condition not in {6, 24}:
            raise RuntimeError(
                "batched reward requires six policy ranks and either K=6 or official OPSD K=24"
            )
        condition_hash = target_cpu = None
        preparation_error = None
        try:
            condition_hash = payload_sha256(condition)
            target_cpu = local_target.detach().float().cpu()
        except Exception as exception:  # noqa: BLE001 -- align collective sequence first
            preparation_error = f"{type(exception).__name__}: {exception}"
        self._collect_failure(preparation_error)
        condition_hashes: list[str | None] = [None] * world
        torch.distributed.all_gather_object(condition_hashes, condition_hash)
        if len(set(condition_hashes)) != 1:
            raise RuntimeError("rank-local reward conditions differ within one six-candidate wave")
        targets: list[Tensor | None] = [None] * world
        torch.distributed.all_gather_object(targets, target_cpu)
        error = [None]
        responses = None
        if self.accelerator.is_main_process:
            try:
                responses = self.client.score_batch(
                    condition, targets, mode=mode, want_gradient=want_gradient
                )
            except Exception as exception:  # noqa: BLE001 -- broadcast one fail-closed error
                error[0] = f"{type(exception).__name__}: {exception}"
        torch.distributed.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(f"batched pointwise reward failed: {error[0]}")
        local = [None]
        torch.distributed.scatter_object_list(
            local, responses if self.accelerator.is_main_process else None, src=0
        )
        if not isinstance(local[0], dict):
            raise TypeError("batched reward scatter returned an invalid candidate response")
        return local[0]

    def _score_group(self, row, local_candidate: Tensor) -> Tensor:
        if not self._reward_batching_enabled():
            result, error = None, None
            try:
                condition = pointwise_condition(
                    row, self.adapter.teacher_config, self.config.resolution
                )
                result = self.client.score(
                    condition, local_candidate, mode=self.config.reward_readout
                )
                self.active_condition = condition
            except Exception as exception:  # noqa: BLE001 -- legacy distributed gate
                error = f"{type(exception).__name__}: {exception}"
            self._collect_failure(error)
            return self._record_scored_group(row, result)
        result, condition, error = None, None, None
        try:
            condition = pointwise_condition(
                row, self.adapter.teacher_config, self.config.resolution
            )
        except Exception as exception:  # noqa: BLE001 -- all ranks gate before batch collectives
            error = f"{type(exception).__name__}: {exception}"
        self._collect_failure(error)
        refl = self.config.algorithm == "refl"
        result = self._batch_reward_call(
            condition,
            local_candidate,
            mode=self.config.reward_readout,
            want_gradient=refl,
        )
        self.active_condition = condition
        if refl:
            self._cache_refl_observation(row, local_candidate, result)
        return self._record_scored_group(row, result)

    def _cache_refl_observation(self, row, local_candidate: Tensor, response: dict) -> None:
        query = getattr(self.adapter, "last_refl_query", None)
        error = None
        observation = None
        try:
            if (
                not isinstance(query, dict)
                or query.get("condition_id") != _condition_id(row, 0)
                or query.get("predicted_clean") is None
            ):
                raise RuntimeError("ReFL reward response lost its truncated-prefix trajectory")
            with torch.enable_grad():
                leaf = query["predicted_clean"].detach().float().requires_grad_(True)
                image = decode_reward_tensor(self.adapter.generator.vae, leaf)
                if not torch.equal(image[0].detach(), local_candidate.detach().float()):
                    raise RuntimeError("ReFL gradient VAE replay differs from the scored image")
                image_gradient = tensor_from_wire(response["image_gradient"]).to(image)
                gradient = torch.autograd.grad(
                    image,
                    leaf,
                    grad_outputs=image_gradient.unsqueeze(0),
                    create_graph=False,
                    retain_graph=False,
                )[0].detach()
            if not torch.isfinite(gradient).all() or gradient.float().norm() <= 0:
                raise ValueError("ReFL logits reward produced an invalid latent gradient")
            observation = {
                "condition_id": query["condition_id"],
                "seed": query["seed"],
                "score": float(response["score"]),
                "gradient": gradient,
            }
        except Exception as exception:  # noqa: BLE001 -- synchronize before policy backward
            error = f"{type(exception).__name__}: {exception}"
        self._collect_failure(error)
        self.refl_observation = observation

    def _record_scored_group(self, row, result) -> Tensor:
        gathered: list[Any] = [None] * self.accelerator.num_processes
        torch.distributed.all_gather_object(
            gathered,
            {
                "reward": result["score"],
                "discrete_score": result["discrete_score"],
                "expected_score": result["expected_score"],
                "score_token_mass": result["score_token_mass"],
                "metadata": result["metadata"],
            },
        )
        self.reward_watermark += len(gathered)
        rewards = [value["reward"] for value in gathered]

        def write_reward_record():
            if self.accelerator.is_main_process:
                with (self.config.output_dir / "reward-raw.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "update": self.update + 1,
                                "group": self.groups_processed,
                                "condition_id": _condition_id(row, 0),
                                "condition_sha256": payload_sha256(self.active_condition),
                                "protocol": self.config.reward_protocol,
                                "independent_inputs": True,
                                "candidates": gathered,
                                "reward_mean": sum(rewards) / len(rewards),
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )

        self._opsd_stage(write_reward_record)
        return torch.tensor(rewards, device=self.accelerator.device, dtype=torch.float32)

    def _metadata(self) -> dict[str, Any]:
        metadata = {
            **super()._metadata(),
            "format": "rethinkopd-pointwise-rl-v1",
            "algorithm": self.config.algorithm,
            "reward_protocol": self.config.reward_protocol,
            "reward_readout": self.config.reward_readout,
            "reward_prompt_sha256": self.config.reward_prompt_sha256,
            "reward_model_revision": self.config.reward_model_revision,
            "vae_execution": self._attest_vae_execution(),
            "opsd": self.config.raw.get("opsd"),
            "refl": self.config.raw.get("refl"),
            "reward_monitor": asdict(self._monitor_settings()),
            "reward_service_contract": {
                key: value
                for key, value in (self.client.attestation or {}).items()
                if key not in {"status"}
            },
        }
        commit = getattr(self, "artifact_commit", None)
        if commit is not None:
            metadata.update(checkpoint_artifact_binding(commit))
        return metadata

    def _monitor_settings(self) -> MonitorSettings:
        return MonitorSettings.from_raw(self.config.raw.get("reward_monitor"))

    def state_dict(self, *, rank_rng_states=None):
        return {
            **super().state_dict(rank_rng_states=rank_rng_states),
            "reward_monitor": copy.deepcopy(getattr(self, "monitor_state", None)),
            "artifact_commit": copy.deepcopy(getattr(self, "artifact_commit", None)),
            "vae_execution": copy.deepcopy(self._attest_vae_execution()),
        }

    def _restore_extra_state(self, state):
        if state.get("vae_execution") != self.vae_execution:
            raise ValueError("strict resume VAE execution contract differs")
        checkpoint_commit = state.get("artifact_commit")
        bound_commit = getattr(self, "artifact_commit", None)
        if checkpoint_commit is not None or bound_commit is not None:
            restored_commit = validate_artifact_commit(checkpoint_commit or {})
            if restored_commit != bound_commit:
                raise ValueError("strict resume artifact commit differs from checkpoint binding")
            if restored_commit["update"] != self.update:
                raise ValueError("artifact commit update differs from checkpoint update")
        settings = self._monitor_settings()
        restored = copy.deepcopy(state.get("reward_monitor"))
        if settings.enabled:
            if not isinstance(restored, dict) or any(
                restored.get(key) != value for key, value in asdict(settings).items()
            ):
                raise ValueError("strict resume lacks matching fixed reward monitor state")
            if restored["last_update"] > self.update:
                raise ValueError("reward monitor is ahead of checkpoint update")
        self.monitor_state = restored

    def _artifact_jsonl_paths(self) -> tuple[str, ...]:
        """All append-only side effects that may be written by a pointwise run."""

        world = self.config.world_size
        paths = ["reward-raw.jsonl", "update-telemetry.jsonl", "reward-monitor.jsonl"]
        for rank in range(world):
            paths.extend(
                (
                    f"opsd-targets-rank{rank}.jsonl",
                    f"refl-training-rank{rank}.jsonl",
                    f"reward-monitor-requests-rank{rank}.jsonl",
                    f"pointwise-requests-rank{rank}.jsonl",
                )
            )
            paths.extend(
                f"pointwise-shards-rank{rank}/pointwise-shard{shard}-requests.jsonl"
                for shard in range(len(SHARD_PARTITIONS))
            )
        return tuple(paths)

    def _artifact_identity(self) -> tuple[str, str]:
        raw = getattr(self.config, "raw", {})
        run_id = os.environ.get("RETHINKOPD_REWARD_CLUSTER_RUN_ID") or _canonical_sha256(
            {
                "base_config_sha256": self.config.sha256,
                "output_dir": str(self.config.output_dir.resolve()),
            }
        )
        cluster_sha = os.environ.get("RETHINKOPD_REWARD_CLUSTER_CONTRACT_SHA256")
        if cluster_sha is None:
            cluster_sha = raw.get("reward_cluster_contract_sha256")
        if cluster_sha is None:
            cluster_sha = _canonical_sha256(self.client.attestation or {})
        if (
            not isinstance(cluster_sha, str)
            or len(cluster_sha) != 64
            or any(character not in "0123456789abcdef" for character in cluster_sha)
        ):
            raise ValueError("pointwise artifact journal requires a lowercase cluster SHA-256")
        return run_id, cluster_sha

    @staticmethod
    def _aggregate_rpc_watermark(rank_states: list[dict[str, Any]]) -> dict[str, int]:
        if not rank_states:
            raise ValueError("artifact journal requires rank RPC states")
        update = {int(value["update"]) for value in rank_states}
        groups = {int(value["groups_processed"]) for value in rank_states}
        reward = {int(value["policy_reward_watermark"]) for value in rank_states}
        if len(update) != 1 or len(groups) != 1 or len(reward) != 1:
            raise RuntimeError("policy ranks disagree on artifact RPC watermarks")
        logical = physical = logical_gradient = physical_gradient = 0
        for value in rank_states:
            stats = value["client"]
            logical += int(stats.get("logical_completed", stats.get("completed", 0)))
            physical += int(stats.get("physical_completed", stats.get("completed", 0)))
            logical_gradient += int(
                stats.get("logical_gradient_requests", stats.get("gradient_requests", 0))
            )
            physical_gradient += int(
                stats.get("physical_gradient_requests", stats.get("gradient_requests", 0))
            )
        return {
            "logical_completed": logical,
            "physical_completed": physical,
            "logical_gradient_completed": logical_gradient,
            "physical_gradient_completed": physical_gradient,
            "policy_reward_watermark": next(iter(reward)),
            "groups_processed": next(iter(groups)),
            "update": next(iter(update)),
        }

    def save(self, name: str) -> Path:
        """Atomically bind checkpoint state to every committed side-effect prefix."""

        self.accelerator.wait_for_everyone()
        path = self.config.output_dir / f"{name}.pt"
        rank_rng_states: list[dict[str, Any] | None] = [
            None for _ in range(self.accelerator.num_processes)
        ]
        rank_rpc_states: list[dict[str, Any] | None] = [
            None for _ in range(self.accelerator.num_processes)
        ]
        torch.distributed.all_gather_object(rank_rng_states, capture_rng_state())
        torch.distributed.all_gather_object(
            rank_rpc_states,
            {
                "update": self.update,
                "groups_processed": self.groups_processed,
                "policy_reward_watermark": self.reward_watermark,
                "client": self.client.stats(),
            },
        )
        result: list[Any] = [None]
        if self.accelerator.is_main_process:
            try:
                if any(value is None for value in (*rank_rng_states, *rank_rpc_states)):
                    raise RuntimeError("failed to gather checkpoint state from every policy rank")
                run_id, cluster_sha = self._artifact_identity()
                commit = capture_artifact_commit(
                    self.config.output_dir,
                    jsonl_paths=self._artifact_jsonl_paths(),
                    monitor_root="reward-monitor-images",
                    rpc_watermark=self._aggregate_rpc_watermark(
                        [value for value in rank_rpc_states if value is not None]
                    ),
                    update=self.update,
                    run_id=run_id,
                    reward_cluster_contract_sha256=cluster_sha,
                )
                self.artifact_commit = commit
                save_checkpoint_atomic(
                    path,
                    self.state_dict(
                        rank_rng_states=[value for value in rank_rng_states if value is not None]
                    ),
                    metadata=self._metadata(),
                )
                result[0] = {"commit": commit, "error": None}
            except Exception as exception:  # noqa: BLE001 -- unblock every policy rank.
                result[0] = {
                    "commit": None,
                    "error": f"{type(exception).__name__}: {exception}",
                }
        torch.distributed.broadcast_object_list(result, src=0)
        if not isinstance(result[0], dict) or result[0].get("error") is not None:
            raise RuntimeError(f"pointwise checkpoint commit failed: {result[0]}")
        self.artifact_commit = validate_artifact_commit(result[0]["commit"])
        self.accelerator.wait_for_everyone()
        return path

    def resume(self, path: str | Path, *, recover_artifacts: bool = True) -> None:
        """Strictly validate, archive, and roll side effects back before state restore."""

        checkpoint = Path(path)

        def validate_checkpoint():
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = payload.get("state") or {}
            commit = validate_artifact_commit(state.get("artifact_commit") or {})
            self.artifact_commit = commit
            validated = load_checkpoint(checkpoint, self._metadata())
            if validated.get("artifact_commit") != commit:
                raise ValueError("checkpoint artifact state changed during validation")
            if int(validated.get("update", -1)) != commit["update"]:
                raise ValueError("checkpoint and artifact commit updates differ")
            return validated

        self._opsd_stage(validate_checkpoint)
        if recover_artifacts:

            def recover():
                if not self.accelerator.is_main_process:
                    return None
                archive = (
                    self.config.output_dir.parent
                    / f"{self.config.output_dir.name}.artifact-recovery"
                    / (
                        f"{checkpoint.stem}-{self.artifact_commit['commit_sha256'][:16]}-"
                        f"{time.time_ns()}"
                    )
                )
                return recover_artifacts_to_commit(
                    self.config.output_dir,
                    self.artifact_commit,
                    archive_dir=archive,
                )

            self._opsd_stage(recover)
            self.accelerator.wait_for_everyone()
        super().resume(checkpoint)

    def _reserved_rows(self, *, monitor: bool, count: int):
        settings = self._monitor_settings()
        planned = self.config.max_updates * self.config.conditions_per_update
        state = self.sampler.state_dict()
        if state["epoch"] != 0 or state["cursor"] > planned:
            raise ValueError("fixed monitor/final probes require an epoch-zero training prefix")
        order = self.sampler._order()
        monitor_start = planned + self.config.unseen_probe_count
        if monitor_start + settings.count > len(order):
            raise ValueError("condition pool cannot reserve disjoint training/final/monitor cases")
        start = monitor_start if monitor else planned
        limit = settings.count if monitor else self.config.unseen_probe_count
        if not isinstance(count, int) or not 0 < count <= limit:
            raise ValueError("invalid reserved probe count")
        return [(key, self.rows_by_id[key], settings.seed) for key in order[start : start + count]]

    def _probe_rows(self, count):
        if self._monitor_settings().enabled:
            return self._reserved_rows(monitor=False, count=count)
        return super()._probe_rows(count)

    def _probe_selection_contract(self, selected):
        if not self._monitor_settings().enabled:
            return super()._probe_selection_contract(selected)
        expected = self._reserved_rows(monitor=False, count=len(selected))
        if [(key, seed) for key, _, seed in selected] != [(key, seed) for key, _, seed in expected]:
            raise ValueError("final probes differ from the fixed planned training-tail reserve")
        state = self.sampler.state_dict()
        if state["cursor"] != self.update * self.config.conditions_per_update:
            raise ValueError("actual trained prefix disagrees with sampler cursor")
        order = self.sampler._order()
        trained = order[: state["cursor"]]
        probes = [key for key, _, _ in selected]
        monitor_ids = [
            key
            for key, _, _ in self._reserved_rows(monitor=True, count=self._monitor_settings().count)
        ]
        if set(trained) & set(probes) or set(probes) & set(monitor_ids):
            raise ValueError("fixed final probes overlap training or adaptive monitoring")
        return {
            "selection": "planned_training_tail_reserved",
            "sampler_state_before_probe": state,
            "condition_pool_size": len(order),
            "trained_condition_count": len(trained),
            "trained_condition_ids_sha256": _canonical_sha256(trained),
            "probe_condition_count": len(probes),
            "probe_condition_ids_sha256": _canonical_sha256(probes),
            "train_probe_intersection_count": 0,
            "monitor_probe_intersection_count": 0,
            "planned_training_count": self.config.max_updates * self.config.conditions_per_update,
            "planned_updates": self.config.max_updates,
            "reserved_start": self.config.max_updates * self.config.conditions_per_update,
            "monitor_condition_ids": monitor_ids,
            "monitor_condition_ids_sha256": _canonical_sha256(monitor_ids),
            "seed": self._monitor_settings().seed,
        }

    @contextlib.contextmanager
    def _preserve_training_trajectory(self):
        """Monitoring must neither advance training RNG/sampler nor alter train/eval state."""
        rng = capture_rng_state()
        sampler = copy.deepcopy(self.sampler.state_dict())
        generator = self.adapter.generator
        scheduler = generator.pipe.scheduler
        scheduler_state = copy.deepcopy(scheduler.__dict__)
        query = getattr(self.adapter, "last_query", None)
        modes = {}
        for root in (generator.transformer, generator.vae):
            if isinstance(root, torch.nn.Module):
                modes.update({module: module.training for module in root.modules()})
                root.eval()
        try:
            yield
        finally:
            for module, training in modes.items():
                module.training = training
            scheduler.__dict__.clear()
            scheduler.__dict__.update(scheduler_state)
            self.adapter.last_query = query
            self.sampler.load_state_dict(sampler)
            restore_rng_state(rng)

    def _monitor_observation(self):
        settings = self._monitor_settings()
        selected = self._reserved_rows(monitor=True, count=settings.count)
        rank, world = self.accelerator.process_index, self.accelerator.num_processes
        client = PointwiseRewardClient(
            _primary_reward_endpoint(self.config),
            self.config.output_dir / f"reward-monitor-requests-rank{rank}.jsonl",
        )
        client.attestation = self.client.attestation
        local_cases = []
        with self._preserve_training_trajectory(), torch.no_grad():
            for offset in range(0, len(selected), world):

                def evaluate_case(index=offset + rank):
                    if index >= len(selected):
                        return
                    identifier, row, seed = selected[index]
                    condition = pointwise_condition(
                        row, self.adapter.teacher_config, self.config.resolution
                    )
                    clean = self.adapter.sample_clean(
                        row, seed, state=self._deployment_policy_state()
                    )
                    candidate = self._candidate_for_reward(clean)
                    result = client.score(condition, candidate, mode="expectation")
                    folder = (
                        self.config.output_dir
                        / "reward-monitor-images"
                        / f"update-{self.update:04d}"
                    )
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"{index:02d}-{_canonical_sha256(identifier)[:12]}.png"
                    if path.exists():
                        raise FileExistsError(f"refusing to overwrite monitor evidence: {path}")
                    pixels = candidate.detach().float().cpu().permute(1, 2, 0).numpy()
                    Image.fromarray((pixels * 255).round().astype(np.uint8)).save(path)
                    local_cases.append(
                        {
                            "index": index,
                            "condition_id": identifier,
                            "seed": seed,
                            "condition_sha256": payload_sha256(condition),
                            "expected_score": result["expected_score"],
                            "discrete_score": result["discrete_score"],
                            "image_path": str(path),
                            "image_sha256": file_sha256(path),
                            "target_tensor_sha256": payload_sha256(tensor_to_wire(candidate)),
                            "response_metadata": result["metadata"],
                        }
                    )

                self._opsd_stage(evaluate_case)
            gathered = [None] * world
            torch.distributed.all_gather_object(gathered, local_cases)
        cases = sorted(
            [case for group in gathered for case in group], key=lambda case: case["index"]
        )
        if [case["condition_id"] for case in cases] != [key for key, _, _ in selected]:
            raise RuntimeError("monitor rank gathering lost or duplicated a fixed case")
        return {"update": self.update, "cases": cases}

    def _run_monitor(self):
        settings = self._monitor_settings()
        previous = getattr(self, "monitor_state", None)
        observation = self._monitor_observation()
        updated = self._opsd_stage(lambda: advance_monitor(previous, observation, settings))
        record = updated["last_observation"]
        record.update(
            {
                "policy_state": self._deployment_policy_state(),
                "readout": "expectation",
                "training_readout": self.config.reward_readout,
                "adaptive_monitor_not_final_evaluation": True,
                "best_mean": updated["best_mean"],
                "best_update": updated["best_update"],
                "min_delta": settings.min_delta,
                "patience": settings.patience,
                "minimum_updates": settings.minimum_updates,
                "stop_reason": updated["stop_reason"],
                "optimizer_updates": self.optimizer_updates,
                "training_telemetry": self.last_update_telemetry,
                "png_changed_from_baseline": sum(
                    case["image_sha256"] != original
                    for case, original in zip(
                        record["cases"], updated["baseline_image_sha256"], strict=True
                    )
                ),
            }
        )

        def write_record():
            if self.accelerator.is_main_process:
                with (self.config.output_dir / "reward-monitor.jsonl").open("a") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                    handle.flush()

        self._opsd_stage(write_record)
        self.monitor_state = updated
        if updated["stop_reason"] == "minimum_expected_reward_not_met":
            raise RuntimeError(
                "fixed expected-reward monitor did not strictly beat its update threshold"
            )
        if settings.require_nondecreasing and updated["regression_detected"]:
            raise RuntimeError(
                "fixed expected-reward monitor regressed; fail closed before next update"
            )
        return updated["early_stopped"]

    def _on_run_start(self):
        if not self._monitor_settings().enabled:
            return
        previous = getattr(self, "monitor_state", None)
        if previous and previous["early_stopped"]:
            raise RuntimeError(
                "reward monitor already requested an early stop; no automatic restart"
            )

        def validate_log():
            if not self.accelerator.is_main_process:
                return
            path = self.config.output_dir / "reward-monitor.jsonl"
            records = (
                [json.loads(line) for line in path.read_text().splitlines()]
                if path.exists()
                else []
            )
            if previous:
                if (
                    len(records) != previous["observations"]
                    or records[-1] != previous["last_observation"]
                ):
                    raise ValueError("monitor log does not match strict checkpoint state")
            elif records or self.update != 0:
                raise ValueError("fresh reward monitor requires empty evidence and update zero")

        self._opsd_stage(validate_log)
        if not previous:
            self._run_monitor()

    def _on_update_end(self):
        settings = self._monitor_settings()
        if settings.enabled and self.update % settings.every_updates == 0:
            return self._run_monitor()
        return False

    def _run_report_fields(self):
        settings = self._monitor_settings()
        state = getattr(self, "monitor_state", None) or {}
        stopped = bool(state.get("early_stopped", False))
        monitor = {**asdict(settings), **copy.deepcopy(state)}
        monitor.update(
            {
                "policy_state": self._deployment_policy_state(),
                "readout": "expectation",
                "training_readout": self.config.reward_readout,
                "log_path": str(self.config.output_dir / "reward-monitor.jsonl"),
            }
        )
        if settings.enabled:
            selected = self._reserved_rows(monitor=True, count=settings.count)
            ids = [key for key, _, _ in selected]
            monitor["selection_contract"] = {
                "condition_ids": ids,
                "condition_ids_sha256": _canonical_sha256(ids),
                "seed": settings.seed,
                "pool_size": len(self.rows_by_id),
                "reserved_start": self.config.max_updates * self.config.conditions_per_update
                + self.config.unseen_probe_count,
                "order_sha256": _canonical_sha256(self.sampler._order()),
                "train_monitor_intersection_count": 0,
                "final_monitor_intersection_count": 0,
                "source_condition_sha256": [item[2] for item in state.get("identities", [])],
            }
        fields = {
            "early_stopped": stopped,
            "stop_reason": state.get("stop_reason"),
            "requested_updates": self.config.max_updates,
            "completed_requested_updates": self.update == self.config.max_updates and not stopped,
            "reward_monitor": monitor,
            "vae_execution": copy.deepcopy(self._attest_vae_execution()),
        }
        if getattr(self.config, "algorithm", None) == "refl":
            refl = self.config.raw["refl"]
            fields["trajectory_budget"] = {
                "actual": self.config.max_updates
                * self.config.conditions_per_update
                * self.config.candidates_per_condition,
                "refl_optimizer_steps": self.config.max_updates,
                "refl_groups_per_step": self.config.conditions_per_update,
                "candidates_per_group": self.config.candidates_per_condition,
                "matched_nft_conditions_per_update": refl[
                    "matched_nft_conditions_per_update"
                ],
                "matched_nft_updates": refl["matched_nft_updates"],
                "matched_nft_total": refl["matched_total_trajectories"],
            }
        return fields

    def _target_reward_gradient(self, latent: Tensor) -> Tensor:
        if not self._reward_batching_enabled():
            gradient, error = None, None
            try:
                with torch.enable_grad():
                    leaf = latent.detach().float().requires_grad_(True)
                    image = decode_reward_tensor(self.adapter.generator.vae, leaf)
                    response = self.client.score(
                        self.active_condition, image[0], mode="expectation", want_gradient=True
                    )
                    image_gradient = tensor_from_wire(response["image_gradient"]).to(image)
                    gradient = torch.autograd.grad(
                        image,
                        leaf,
                        grad_outputs=image_gradient.unsqueeze(0),
                        create_graph=False,
                        retain_graph=False,
                    )[0].detach()
                    if not torch.isfinite(gradient).all():
                        raise ValueError("VAE image-to-latent gradient is non-finite")
            except Exception as exception:  # noqa: BLE001 -- legacy synchronized RPC/VJP gate
                error = f"{type(exception).__name__}: {exception}"
            self._collect_failure(error)
            return gradient
        gradient = image = leaf = None
        error = None
        try:
            with torch.enable_grad():
                leaf = latent.detach().float().requires_grad_(True)
                image = decode_reward_tensor(self.adapter.generator.vae, leaf)
        except Exception as exception:  # noqa: BLE001 -- all ranks gate before batch collectives
            error = f"{type(exception).__name__}: {exception}"
        self._collect_failure(error)
        response, error = None, None
        response = self._batch_reward_call(
            self.active_condition, image[0], mode="expectation", want_gradient=True
        )
        error = None
        try:
            with torch.enable_grad():
                image_gradient = tensor_from_wire(response["image_gradient"]).to(image)
                gradient = torch.autograd.grad(
                    image,
                    leaf,
                    grad_outputs=image_gradient.unsqueeze(0),
                    create_graph=False,
                    retain_graph=False,
                )[0].detach()
                if not torch.isfinite(gradient).all():
                    raise ValueError("VAE image-to-latent gradient is non-finite")
        except Exception as exception:  # noqa: BLE001 -- synchronize VAE VJP validation
            error = f"{type(exception).__name__}: {exception}"
        self._collect_failure(error)
        return gradient

    def _backward_directional_group(self, **kwargs):
        if self.config.algorithm == "nft":
            return super()._backward_directional_group(**kwargs)
        if self.config.algorithm == "refl":
            return self._backward_refl_group(**kwargs)
        query = self.adapter.last_query
        row = kwargs["row"]
        settings = self.config.raw["opsd"]

        def validate_query():
            if (
                query is None
                or query["seed"] != kwargs["candidate_seed"]
                or (query["condition_id"] != _condition_id(row, 0))
            ):
                raise RuntimeError("OPSD query does not belong to the current candidate/condition")
            return OPSDConfig(
                **{key: settings[key] for key in ("rho", "n_ascent", "eta", "query_sigma")},
                curvature_mode=settings.get("curvature_mode", "dual"),
            )

        opsd_config = self._opsd_stage(validate_query)
        rank = kwargs["rank"]
        reward_index = int(kwargs.get("reward_index", rank))
        selected_advantage = None
        selected_branch_weight = None
        if kwargs.get("advantages") is not None:
            selected_advantage = float(kwargs["advantages"][reward_index])
            selected_branch_weight = max(
                0.0,
                min(
                    1.0,
                    selected_advantage / float(settings["adv_clip_max"]) / 2.0 + 0.5,
                ),
            )
        if opsd_config.curvature_mode == "dominant_branch" and selected_branch_weight is None:
            raise ValueError("dominant-branch OPSD requires official normalized advantages")
        targets = build_opsd_targets(
            query_latents=query["latents"],
            old_velocity=query["velocity"],
            query_sigma=query["sigma"],
            config=opsd_config,
            reward_gradient_fn=self._target_reward_gradient,
            branch_weights=(
                torch.tensor(
                    [selected_branch_weight],
                    device=query["latents"].device,
                    dtype=torch.float32,
                )
                if opsd_config.curvature_mode == "dominant_branch"
                else None
            ),
            synchronize_failure=self._collect_failure,
        )

        def fit_query():
            current = self.adapter.predict_query_velocity(
                "current", row, targets.anchor, query["latents"], query["timestep"]
            )
            checked = kwargs["initialization_checked"]
            if self.update == 0 and not checked:
                if not torch.allclose(
                    current.float(), query["velocity"].float(), atol=0.015, rtol=0.015
                ):
                    raise RuntimeError(
                        "initial policy does not reproduce its actual rollout query velocity"
                    )
                checked = True
            advantage_mode = settings.get("advantage_mode", "legacy_matched_optimality")
            branch_weights = (
                {"optimality": kwargs["optimality"][reward_index : reward_index + 1]}
                if advantage_mode == "legacy_matched_optimality"
                else {"advantages": kwargs["advantages"][reward_index : reward_index + 1]}
            )
            loss, _metrics = opsd_loss(
                current_velocity=current,
                old_velocity=query["velocity"],
                query_latents=query["latents"],
                query_sigma=query["sigma"],
                targets=targets,
                **branch_weights,
                beta=self.config.beta,
                adv_clip_max=settings["adv_clip_max"],
                endpoint_target=(
                    kwargs["clean"] if settings.get("target_mode", "replace") == "aux" else None
                ),
                target_mode=settings.get("target_mode", "replace"),
                aux_lambda=float(settings.get("aux_lambda", 0.0)),
            )
            return loss, checked

        loss, checked = self._opsd_stage(fit_query)
        query_loss_lambda = self._query_loss_lambda()
        candidates = int(getattr(self.config, "candidates_per_condition", 6))
        world_size = int(getattr(self.config, "world_size", 6))
        local_candidates = candidates // world_size
        self.accelerator.backward(
            loss
            * query_loss_lambda
            / (self.config.conditions_per_update * local_candidates)
        )
        nft_aux_lambda = self._nft_auxiliary_lambda()
        nft_aux_timesteps = int(settings.get("nft_aux_timesteps", 0))
        nft_aux_beta = self._nft_auxiliary_beta()
        nft_aux_kl_weight = self._nft_auxiliary_kl_weight()
        nft_losses: list[float] = []
        if nft_aux_lambda > 0:
            nft_losses, nft_checked = self._backward_nft_directional_group(
                **kwargs,
                timestep_count=nft_aux_timesteps,
                loss_multiplier=nft_aux_lambda,
                beta=nft_aux_beta,
                kl_weight=nft_aux_kl_weight,
            )
            checked = checked and nft_checked
        record = {
            "update": self.update + 1,
            "group": kwargs.get("group_index", self.groups_processed),
            "candidate_index": reward_index,
            "query_index": query["index"],
            "query_sigma": query["sigma"].item(),
            "query_timestep": query["timestep"].item(),
            "target_gradient_evaluations": targets.gradient_evaluations,
            "target_gradient_norm": targets.first_gradient_norm.item(),
            "target_radius": targets.budget.item(),
            "positive_delta_l2": float((targets.positive - targets.anchor).norm()),
            "negative_delta_l2": float((targets.negative - targets.anchor).norm()),
            "loss": float(loss.detach()),
            "query_loss_lambda": query_loss_lambda,
            "advantage_mode": settings.get("advantage_mode", "legacy_matched_optimality"),
            "advantage": selected_advantage,
            "branch_weight": selected_branch_weight,
            "curvature_mode": opsd_config.curvature_mode,
            "target_mode": settings.get("target_mode", "replace"),
            "aux_lambda": float(settings.get("aux_lambda", 0.0)),
            "nft_aux_lambda": nft_aux_lambda,
            "nft_aux_timesteps": nft_aux_timesteps,
            "nft_aux_beta": nft_aux_beta,
            "nft_aux_kl_weight": nft_aux_kl_weight,
            "curvature_branch": (
                "positive"
                if targets.curvature_branch is not None and bool(targets.curvature_branch.item())
                else "negative"
                if targets.curvature_branch is not None
                else "dual"
            ),
            "update_global_reward_std": kwargs.get("global_reward_std"),
        }

        def write_opsd_record():
            with (self.config.output_dir / f"opsd-targets-rank{rank}.jsonl").open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

        self._opsd_stage(write_opsd_record)
        return [float(loss.detach()), *nft_losses], checked

    def _backward_refl_group(self, **kwargs):
        query = getattr(self.adapter, "last_refl_query", None)
        observation = getattr(self, "refl_observation", None)
        row = kwargs["row"]

        def validate():
            if (
                not isinstance(query, dict)
                or not isinstance(observation, dict)
                or query.get("seed") != kwargs["candidate_seed"]
                or observation.get("seed") != kwargs["candidate_seed"]
                or query.get("condition_id") != _condition_id(row, 0)
                or observation.get("condition_id") != _condition_id(row, 0)
            ):
                raise RuntimeError("ReFL query/reward does not belong to this trajectory")

        self._opsd_stage(validate)
        velocity = self.adapter.predict_query_velocity(
            "current",
            row,
            query["predicted_clean"],
            query["latents"],
            query["timestep"],
        )
        checked = kwargs["initialization_checked"]
        if self.update == 0 and not checked:
            if not torch.allclose(velocity.float(), query["velocity"].float(), atol=0, rtol=0):
                raise RuntimeError("ReFL gradient call does not replay its scored denoiser call")
            checked = True
        sigma = query["sigma"].to(query["latents"]).reshape(
            1, *([1] * (query["latents"].ndim - 1))
        )
        predicted_clean = query["latents"].float() - sigma.float() * velocity.float()
        settings = self.config.raw["refl"]
        surrogate, metrics = refl_hinge_surrogate(
            predicted_clean,
            observation["gradient"],
            reward=observation["score"],
            config=ReFLConfig(
                grad_scale=float(settings["grad_scale"]),
                hinge_margin=float(settings["hinge_margin"]),
                late_fraction=float(settings["late_fraction"]),
            ),
        )
        self.accelerator.backward(surrogate / self.config.conditions_per_update)
        record = {
            "update": self.update + 1,
            "group": self.groups_processed,
            "candidate_index": int(kwargs.get("reward_index", kwargs["rank"])),
            "seed": query["seed"],
            "late_seed": query["late_seed"],
            "late_index": query["index"],
            "late_sigma": float(query["sigma"]),
            "prefix_forwards": query["prefix_forwards"],
            "late_denoiser_forwards_with_grad": 1,
            "suffix_forwards_skipped": query["suffix_forwards_skipped"],
            **metrics,
        }

        def write_record():
            rank = self.accelerator.process_index
            with (self.config.output_dir / f"refl-training-rank{rank}.jsonl").open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

        self._opsd_stage(write_record)
        return [float(metrics["hinge"])], checked

    def _nft_auxiliary_lambda(self) -> float:
        settings = self.config.raw["opsd"]
        schedule = settings.get("nft_aux_lambda_schedule", [])
        return float(schedule[self.update] if schedule else settings.get("nft_aux_lambda", 0.0))

    def _query_loss_lambda(self) -> float:
        schedule = self.config.raw["opsd"].get("query_loss_lambda_schedule", [])
        return float(schedule[self.update] if schedule else 1.0)

    def _nft_auxiliary_beta(self) -> float:
        settings = self.config.raw["opsd"]
        schedule = settings.get("nft_aux_beta_schedule", [])
        return float(
            schedule[self.update]
            if schedule
            else settings.get("nft_aux_beta", self.config.beta)
        )

    def _nft_auxiliary_kl_weight(self) -> float:
        settings = self.config.raw["opsd"]
        schedule = settings.get("nft_aux_kl_weight_schedule", [])
        return float(
            schedule[self.update]
            if schedule
            else settings.get("nft_aux_kl_weight", getattr(self.config, "kl_weight", 0.0))
        )

    def _prepare_optimizer_for_update(self) -> bool:
        if self.config.algorithm != "opsd":
            return False
        scheduled = self.config.raw["opsd"].get("optimizer_reset_before_updates", [])
        if self.update + 1 not in scheduled:
            return False
        optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
        if self.update > 0 and not optimizer.state:
            raise RuntimeError("scheduled optimizer reset found no AdamW state to clear")
        optimizer.state.clear()
        return True

    def _directional_evaluations_per_group(self) -> int:
        if self.config.algorithm == "nft":
            return super()._directional_evaluations_per_group()
        if self.config.algorithm == "refl":
            return 1
        settings = self.config.raw["opsd"]
        nft_aux_schedule = settings.get("nft_aux_lambda_schedule", [])
        nft_aux_enabled = bool(nft_aux_schedule) or float(settings.get("nft_aux_lambda", 0.0)) > 0
        return 1 + (int(settings.get("nft_aux_timesteps", 0)) if nft_aux_enabled else 0)

    def _rollout_policy_state(self) -> str:
        return "current" if self.config.algorithm == "refl" else super()._rollout_policy_state()

    def _sampler_outer_iteration(self) -> int:
        if self.config.algorithm != "refl":
            return super()._sampler_outer_iteration()
        matched_conditions = int(
            self.config.raw["refl"]["matched_nft_conditions_per_update"]
        )
        return self.groups_processed // matched_conditions

    def render_pre_post_probe(self, pre_checkpoint, post_checkpoint, *, count=4) -> Path:
        """Separate image files and paired metadata only: never build a candidate collage."""
        selected = self._probe_rows(count)
        selection = self._probe_selection_contract(selected)
        self.resume(pre_checkpoint, recover_artifacts=False)
        pre = self._render_probe_label("pre-rl", selected)
        self.resume(post_checkpoint, recover_artifacts=False)
        post = self._render_probe_label("post-rl", selected)
        path = self.config.output_dir / "probe-visuals/PROBE_SAMPLES.json"
        if self.accelerator.is_main_process:
            path.write_text(
                json.dumps(
                    {
                        "complete": True,
                        "human_review_complete": False,
                        "candidate_collage": False,
                        "route": self.config.route,
                        "backbone": self.config.backbone,
                        "run_metadata": self._metadata(),
                        "selection_contract": selection,
                        "pre_checkpoint_sha256": file_sha256(Path(pre_checkpoint)),
                        "post_checkpoint_sha256": file_sha256(Path(post_checkpoint)),
                        "samples": [
                            {"pre": before, "post": after}
                            for before, after in zip(pre, post, strict=True)
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
        self.accelerator.wait_for_everyone()
        self.resume(post_checkpoint, recover_artifacts=False)
        return path
