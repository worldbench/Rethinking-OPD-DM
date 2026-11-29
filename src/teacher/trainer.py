"""Native edit-token LoRA SFT engine for SD3.5 and Z-Image teachers."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from src.teacher.config import TeacherConfig
from src.teacher.data import TrainingDataset, load_training_dataset
from src.teacher.edit_conditioning import (
    SD35EditTransformer,
    assert_zimage_omni_capability,
    encode_edit_condition,
    encode_zimage_omni_prompt,
    load_edit_adapter,
    pack_edit_condition,
    save_edit_adapter,
)
from src.teacher.images import prepare_sample
from src.teacher.prompting import budget_edit_prompt

_OPTIONAL_RESUME_SOURCE_FIELDS = (
    "external_multi_sources",
    "external_parquet_multi_sources",
    "external_parquet_edit_sources",
)


def _normalize_resume_contract(value: Any) -> dict[str, Any]:
    """Normalize additive empty source fields in older strict checkpoints."""
    normalized = dict(value or {})
    for field in _OPTIONAL_RESUME_SOURCE_FIELDS:
        normalized.setdefault(field, [])
    return normalized


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _code_sha() -> str:
    """Hash the executable project source, including uncommitted rsynced edits."""

    root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    for directory in (root / "src", root / "eval", root / "scripts" / "teachers"):
        if directory.is_dir():
            candidates.extend(directory.rglob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(candidates, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class TeacherTrainer:
    def __init__(self, config: TeacherConfig):
        self.config = config
        self.accelerator = None
        self.pipe = None
        self.transformer = None
        self.vae = None
        self.optimizer = None
        self.noise_scheduler = None
        self.lr_scheduler = None
        self.weight_dtype = torch.float32
        self.dataset: TrainingDataset | None = None
        self.global_step = 0
        self.last_edit_metadata: dict[str, Any] | None = None
        self.epoch = 0
        self.record_offset = 0
        self.consumed_records = 0
        self.resume_metadata: dict[str, Any] | None = None

    def _load_dataset(self) -> TrainingDataset:
        return load_training_dataset(
            self.config.dataset_sources,
            self.config.route,
            self.config.external_edit_sources,
            self.config.external_multi_sources,
            self.config.external_parquet_multi_sources,
            self.config.external_parquet_edit_sources,
        )

    def validate_inputs(self, *, require_files: bool = True) -> None:
        if self.config.seed != 2026:
            raise ValueError("Only seed 2026 is permitted")
        if require_files:
            for source in self.config.dataset_sources:
                if not source.dataset_dir.is_dir():
                    raise FileNotFoundError(source.dataset_dir)
            self.dataset = self._load_dataset()
            if self.dataset.release.rows != self.config.train_rows:
                raise ValueError(
                    f"Configured train_rows={self.config.train_rows}, but frozen release(s) "
                    f"contain {self.dataset.release.rows} rows"
                )
            validate_external = getattr(self.dataset, "validate_first_records", None)
            if validate_external is not None:
                validate_external()
            if self.config.parent_checkpoint is not None:
                self._parent_contract()

    def prepare(self, *, write_run_contract: bool = True) -> None:
        from accelerate import Accelerator
        from accelerate.utils import set_seed
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.optimization import get_scheduler
        from peft import LoraConfig

        self.validate_inputs(require_files=True)
        self.accelerator = Accelerator(
            mixed_precision=self.config.mixed_precision,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
        )
        if (
            self.config.formal_epoch_contract
            and self.accelerator.num_processes != self.config.expected_world_size
        ):
            raise RuntimeError(
                "Formal teacher run requires "
                f"world_size={self.config.expected_world_size}, got "
                f"{self.accelerator.num_processes}"
            )
        set_seed(self.config.seed, device_specific=False)
        self.weight_dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "no": torch.float32,
        }[self.config.mixed_precision]
        if self.config.backbone == "sd35":
            from diffusers import StableDiffusion3Pipeline

            pipeline_options: dict[str, Any] = {"torch_dtype": self.weight_dtype}
            if not self.config.load_t5:
                pipeline_options.update(text_encoder_3=None, tokenizer_3=None)
            self.pipe = StableDiffusion3Pipeline.from_pretrained(
                self.config.pretrained_model,
                **pipeline_options,
            )
        else:
            from diffusers import ZImagePipeline

            self.pipe = ZImagePipeline.from_pretrained(
                self.config.pretrained_model,
                torch_dtype=self.weight_dtype,
            )
        base_transformer = self.pipe.transformer
        self.vae = self.pipe.vae
        base_transformer.requires_grad_(False)
        self.vae.requires_grad_(False).eval()
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            encoder = getattr(self.pipe, name, None)
            if encoder is not None:
                encoder.requires_grad_(False).eval()
        self.pipe.to(self.accelerator.device)
        if hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()
        if self.config.gradient_checkpointing and hasattr(
            base_transformer, "enable_gradient_checkpointing"
        ):
            base_transformer.enable_gradient_checkpointing()
        if self.config.backbone == "zimage" and self.config.input_mode != "t2i":
            assert_zimage_omni_capability(base_transformer)
        base_transformer.add_adapter(
            LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                init_lora_weights="gaussian",
                target_modules=list(self.config.lora_target_modules),
            )
        )
        self.transformer = (
            SD35EditTransformer(base_transformer, max_references=self.config.max_references)
            if self.config.backbone == "sd35" and self.config.input_mode != "t2i"
            else base_transformer
        )
        trainable = [
            parameter for parameter in self.transformer.parameters() if parameter.requires_grad
        ]
        if not trainable:
            raise RuntimeError("No trainable LoRA parameters were created")
        for parameter in trainable:
            parameter.data = parameter.data.float()
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            self.config.pretrained_model,
            subfolder="scheduler",
        )
        self.lr_scheduler = get_scheduler(
            self.config.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=self.config.lr_warmup_steps,
            num_training_steps=self.config.max_train_steps,
        )
        self.transformer, self.optimizer, self.lr_scheduler = self.accelerator.prepare(
            self.transformer, self.optimizer, self.lr_scheduler
        )
        if write_run_contract:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            self._write_run_contract()

    def run(self, *, stop_after_step: int | None = None) -> None:
        if self.transformer is None:
            self.prepare()
        assert self.dataset is not None
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        iterator = iter(
            self.dataset.records(
                epoch=self.epoch,
                start_offset=self.record_offset,
                shard_index=self.accelerator.process_index,
                num_shards=self.accelerator.num_processes,
            )
        )
        started = time.time()
        target_step = self.config.max_train_steps
        if stop_after_step is not None:
            if stop_after_step <= self.global_step:
                raise ValueError("stop_after_step must exceed the restored global step")
            target_step = min(target_step, stop_after_step)
        while self.global_step < target_step:
            try:
                row = next(iterator)
            except StopIteration:
                self.epoch += 1
                self.record_offset = 0
                if self.config.formal_epoch_contract and self.epoch >= self.config.num_train_epochs:
                    raise RuntimeError(
                        "Formal train-only stream ended before max_train_steps; "
                        "the epoch/global-batch contract is inconsistent"
                    )
                iterator = iter(
                    self.dataset.records(
                        epoch=self.epoch,
                        shard_index=self.accelerator.process_index,
                        num_shards=self.accelerator.num_processes,
                    )
                )
                row = next(iterator)
            loss = self._train_record(row)
            self.record_offset += 1
            self.consumed_records += 1
            if self.accelerator.sync_gradients:
                self.global_step += 1
                if self.accelerator.is_main_process:
                    print(
                        f"[teacher] step={self.global_step} route={self.config.route} "
                        f"backbone={self.config.backbone} loss={loss:.6f}",
                        flush=True,
                    )
                if self.config.should_save_intermediate(self.global_step):
                    self.save(f"step-{self.global_step}")
        elapsed_seconds = time.time() - started
        global_consumed_records = self.consumed_records * self.accelerator.num_processes
        if (
            self.config.formal_epoch_contract
            and stop_after_step is None
            and global_consumed_records != self.config.train_rows * self.config.num_train_epochs
        ):
            raise RuntimeError(
                f"Formal run consumed {global_consumed_records} records; expected "
                f"{self.config.train_rows * self.config.num_train_epochs}"
            )
        runtime_metrics: dict[str, Any] = {
            "elapsed_seconds": elapsed_seconds,
            "world_size": self.accelerator.num_processes,
            "global_consumed_records": global_consumed_records,
        }
        if torch.cuda.is_available():
            runtime_metrics.update(
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
            )
        self.save("final", **runtime_metrics)
        self.accelerator.end_training()

    def _train_record(self, row: dict[str, Any]) -> float:
        self.transformer.train()
        with self.accelerator.accumulate(self.transformer):
            loss = self._loss(row, generator=None)
            self.accelerator.backward(loss)
            if self.accelerator.sync_gradients and self.config.gradient_clip > 0:
                parameters = [p for p in self.transformer.parameters() if p.requires_grad]
                self.accelerator.clip_grad_norm_(parameters, self.config.gradient_clip)
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
        return float(loss.detach().float().item())

    def _loss(self, row: dict[str, Any], generator: torch.Generator | None) -> torch.Tensor:
        from diffusers.training_utils import (
            compute_density_for_timestep_sampling,
            compute_loss_weighting_for_sd3,
        )

        batch = prepare_sample(row, self.config.resolution, self.config.max_references)
        encoded = encode_edit_condition(
            self.vae,
            batch,
            device=self.accelerator.device,
            dtype=self.weight_dtype,
            target_sample=self.config.backbone == "sd35",
            generator=generator,
        )
        target = encoded.target_latent
        noise = torch.randn(
            target.shape,
            generator=generator,
            device=target.device,
            dtype=target.dtype,
        )
        u = compute_density_for_timestep_sampling(
            weighting_scheme=self.config.weighting_scheme,
            batch_size=target.shape[0],
            logit_mean=self.config.logit_mean,
            logit_std=self.config.logit_std,
            mode_scale=self.config.mode_scale,
            device=target.device,
            generator=generator,
        )
        indices = (u * self.noise_scheduler.config.num_train_timesteps).long()
        scheduler_timesteps = self.noise_scheduler.timesteps.to(target.device)
        timesteps = scheduler_timesteps[indices]
        sigmas = self._get_sigmas(timesteps, target.ndim, target.dtype)
        noisy_target = (1.0 - sigmas) * target + sigmas * noise
        packed = pack_edit_condition(
            batch,
            encoded,
            noisy_target,
            patch_size=(
                int(self.pipe.transformer.config.patch_size)
                if self.config.backbone == "sd35"
                else 2
            ),
            sequence_multiple=32 if self.config.backbone == "zimage" else 1,
        )
        prompt_budget = self._budget_prompt(batch)
        packed = replace(
            packed,
            prompt=prompt_budget.text,
            prompt_variants=prompt_budget.encoder_texts,
        )
        self.last_edit_metadata = packed.card_metadata()
        self.last_edit_metadata["prompt_budget"] = prompt_budget.card_metadata()
        model_pred = self._predict(packed, timesteps)
        if self.config.precondition_outputs:
            model_pred = model_pred * (-sigmas) + noisy_target
        if model_pred.shape != target.shape:
            message = (
                f"Target-only prediction shape mismatch: {tuple(model_pred.shape)} "
                f"!= {tuple(target.shape)}"
            )
            raise RuntimeError(message)
        flow_target = target if self.config.precondition_outputs else noise - target
        weighting = compute_loss_weighting_for_sd3(
            weighting_scheme=self.config.weighting_scheme, sigmas=sigmas
        )
        return (
            (weighting.float() * (model_pred.float() - flow_target.float()).square())
            .reshape(target.shape[0], -1)
            .mean(dim=1)
            .mean()
        )

    def _predict(self, packed, timesteps: torch.Tensor):
        if self.config.backbone == "sd35":
            prompts = packed.prompt_variants or (packed.prompt,) * 3
            with torch.no_grad():
                prompt_embeds, _, pooled, _ = self.pipe.encode_prompt(
                    prompt=[prompts[0]],
                    prompt_2=[prompts[1]],
                    prompt_3=[prompts[2]],
                    device=self.accelerator.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                    max_sequence_length=self.config.max_sequence_length,
                )
            transformer_kwargs = {
                "hidden_states": packed.noisy_target,
                "timestep": timesteps,
                "encoder_hidden_states": prompt_embeds.to(self.weight_dtype),
                "pooled_projections": pooled.to(self.weight_dtype),
                "return_dict": False,
            }
            if packed.condition_latents:
                transformer_kwargs["condition_latents"] = packed.condition_latents
            return self.transformer(
                **transformer_kwargs,
            )[0]
        timestep_normalized = (1000 - timesteps) / 1000
        if not packed.condition_latents:
            with torch.no_grad():
                prompt_embeds, _ = self.pipe.encode_prompt(
                    prompt=[packed.prompt],
                    max_sequence_length=self.config.max_sequence_length,
                )
            inputs = list(packed.noisy_target.unsqueeze(2).unbind(dim=0))
            output = self.transformer(
                inputs,
                timestep_normalized,
                prompt_embeds,
                return_dict=False,
            )[0]
        else:
            with torch.no_grad():
                prompt_embeds = encode_zimage_omni_prompt(
                    self.pipe,
                    packed.prompt,
                    num_condition_images=len(packed.condition_latents),
                    device=self.accelerator.device,
                    max_sequence_length=self.config.max_sequence_length,
                )
            image_segments = [latent.squeeze(0).unsqueeze(1) for latent in packed.condition_latents]
            image_segments.append(packed.noisy_target.squeeze(0).unsqueeze(1))
            output = self.transformer(
                x=[image_segments],
                t=timestep_normalized,
                cap_feats=prompt_embeds,
                siglip_feats=[None],
                image_noise_mask=[list(packed.image_noise_mask)],
                return_dict=False,
            )[0]
        return -torch.stack(output, dim=0).squeeze(2)

    def _budget_prompt(self, batch):
        if not batch.reference_roles:

            class _Unchanged:
                text = batch.instruction
                encoder_texts = (
                    (batch.instruction,) * 3
                    if self.config.backbone == "sd35"
                    else (batch.instruction,)
                )

                @staticmethod
                def card_metadata():
                    return {"truncated": False, "policy": "original-t2i-prompt"}

            return _Unchanged()
        if self.config.backbone == "sd35":
            specs = (
                (self.pipe.tokenizer, 75),
                (self.pipe.tokenizer_2, 75),
                (self.pipe.tokenizer_3, self.config.max_sequence_length - 1),
            )
        else:
            specs = ((self.pipe.tokenizer, self.config.max_sequence_length - 32),)
        return budget_edit_prompt(batch.instruction, batch.reference_roles, specs)

    def _get_sigmas(self, timesteps, n_dim: int, dtype):
        sigmas = self.noise_scheduler.sigmas.to(device=timesteps.device, dtype=dtype)
        schedule_timesteps = self.noise_scheduler.timesteps.to(timesteps.device)
        indices = [(schedule_timesteps == timestep).nonzero().item() for timestep in timesteps]
        sigma = sigmas[indices].flatten()
        while sigma.ndim < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def save(self, name: str, **metrics: Any) -> None:
        from peft.utils import get_peft_model_state_dict

        self.accelerator.wait_for_everyone()
        local_rank_state = self._capture_rank_state()
        if self.accelerator.num_processes > 1:
            import torch.distributed as dist

            rank_states: list[dict[str, Any] | None] = [
                None for _ in range(self.accelerator.num_processes)
            ]
            dist.all_gather_object(rank_states, local_rank_state)
            if any(state is None for state in rank_states):
                raise RuntimeError("Failed to gather every DDP rank state")
        else:
            rank_states = [local_rank_state]
        if not self.accelerator.is_main_process:
            return
        output = self.config.output_dir / name
        output.mkdir(parents=True, exist_ok=True)
        raw = self.accelerator.unwrap_model(self.transformer)
        base = raw.base if isinstance(raw, SD35EditTransformer) else raw
        state = get_peft_model_state_dict(base)
        if self.config.backbone == "sd35":
            from diffusers import StableDiffusion3Pipeline

            StableDiffusion3Pipeline.save_lora_weights(output, transformer_lora_layers=state)
        else:
            from diffusers import ZImagePipeline

            ZImagePipeline.save_lora_weights(output, transformer_lora_layers=state)
        artifacts = {}
        lora_path = output / "pytorch_lora_weights.safetensors"
        if not lora_path.is_file():
            raise FileNotFoundError(
                f"Diffusers did not write the expected LoRA artifact: {lora_path}"
            )
        artifacts["lora_sha256"] = hashlib.sha256(lora_path.read_bytes()).hexdigest()
        if isinstance(raw, SD35EditTransformer):
            artifacts["edit_adapter_sha256"] = save_edit_adapter(
                raw, output / "EDIT_ADAPTER.safetensors"
            )
        trainer_state_path = output / "TRAINER_STATE.pt"
        self._save_trainer_state(
            trainer_state_path,
            [state for state in rank_states if state is not None],
        )
        artifacts["trainer_state_sha256"] = hashlib.sha256(
            trainer_state_path.read_bytes()
        ).hexdigest()
        card = self._artifact_contract(**metrics)
        card["artifacts"] = artifacts
        card["step"] = self.global_step
        card["epoch"] = self.epoch
        card["record_offset"] = self.record_offset
        card["consumed_records"] = self.consumed_records
        (output / "TEACHER_CARD.json").write_text(
            json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _artifact_contract(self, **extra: Any) -> dict[str, Any]:
        release = self.dataset.release if self.dataset is not None else self._load_dataset().release
        return {
            "format": "rethinkopd-task-teacher-lora-v3",
            "route": self.config.route,
            "input_mode": self.config.input_mode,
            "backbone": self.config.backbone,
            "base_model": self.config.pretrained_model,
            "base_model_revision": self.config.pretrained_revision,
            "seed": self.config.seed,
            "config_sha256": self.config.sha256,
            "dataset": {
                "split": "train",
                "rows": release.rows,
                "release_id": release.release_id,
                "content_root_sha256": release.content_root_sha256,
                "manifest_sha256": release.manifest_sha256,
                "release_json_sha256": release.release_json_sha256,
                "sha256sums_sha256": release.sha256sums_sha256,
                "components": list(release.components),
            },
            "parent": self._parent_contract()
            if self.config.parent_checkpoint is not None
            else None,
            "resume": self.resume_metadata,
            "conditioning": {
                "strategy": self.config.condition_strategy,
                "layout": (
                    "target-only"
                    if self.config.input_mode == "t2i"
                    else "separate-clean-condition-token-sequences"
                ),
                "loss_region": "target-latent-only",
                "max_references": self.config.max_references,
                "condition_pixel_budget": self.config.resolution**2,
                "condition_order": "input-list order; target last",
                "reference_identity": "zero-based ref index plus serialized role",
                "packing": self.last_edit_metadata,
            },
            "load_t5": self.config.load_t5,
            "training": {
                "resolution": self.config.resolution,
                "train_rows": self.config.train_rows,
                "num_train_epochs": self.config.num_train_epochs,
                "expected_world_size": self.config.expected_world_size,
                "micro_batch_size": self.config.micro_batch_size,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                "global_batch_size": self.config.expected_world_size
                * self.config.micro_batch_size
                * self.config.gradient_accumulation_steps,
                "max_train_steps": self.config.max_train_steps,
                "checkpoint_selection": "pre-registered final one-epoch endpoint; no dev split",
                "lr_scheduler": self.config.lr_scheduler,
                "lr_warmup_steps": self.config.lr_warmup_steps,
                "weighting_scheme": self.config.weighting_scheme,
                "precondition_outputs": self.config.precondition_outputs,
            },
            "inference": {
                "resolution": self.config.inference_resolution,
                "num_inference_steps": self.config.inference_steps,
                "guidance_scale": self.config.inference_guidance_scale,
                "cfg_normalization": self.config.inference_cfg_normalization,
                "max_sequence_length": self.config.max_sequence_length,
            },
            "code_sha": _code_sha(),
            "git_commit": _git_commit(),
            **extra,
        }

    def _write_run_contract(self) -> None:
        if not self.accelerator.is_main_process:
            return
        path = self.config.output_dir / "RUN_CONTRACT.json"
        path.write_text(
            json.dumps(self._artifact_contract(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def load_weights(self, checkpoint: str | Path) -> None:
        """Load the paired LoRA/edit-adapter artifact for generation or continued SFT."""
        checkpoint = Path(checkpoint)
        raw = self.accelerator.unwrap_model(self.transformer)
        base = raw.base if isinstance(raw, SD35EditTransformer) else raw
        self._load_lora_into_existing_adapter(base, checkpoint)
        adapter_path = checkpoint / "EDIT_ADAPTER.safetensors"
        if isinstance(raw, SD35EditTransformer):
            if not adapter_path.is_file():
                raise FileNotFoundError(adapter_path)
            load_edit_adapter(raw, adapter_path)

    def load_parent_weights(self) -> None:
        """Warm-start a modality parent while deliberately resetting optimizer state."""

        if self.config.parent_checkpoint is None:
            return
        self._parent_contract()
        self.load_weights(self.config.parent_checkpoint)

    def resume(
        self,
        checkpoint: str | Path,
        *,
        allow_code_change: bool = False,
        write_run_contract: bool = True,
    ) -> None:
        """Strictly resume weights, optimizer/scheduler, cursor, and all RNG streams."""
        checkpoint = Path(checkpoint)
        self.load_weights(checkpoint)
        state_path = checkpoint / "TRAINER_STATE.pt"
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(state_path, map_location="cpu")
        if state.get("version") != 2:
            raise ValueError("Checkpoint trainer-state version is not DDP-rank-safe v2")
        saved_contract = state.get("contract")
        current_contract = self._resume_contract()
        if saved_contract != current_contract:
            saved_without_code = _normalize_resume_contract(saved_contract)
            current_without_code = _normalize_resume_contract(current_contract)
            saved_code_sha = saved_without_code.pop("code_sha", None)
            current_code_sha = current_without_code.pop("code_sha", None)
            if not allow_code_change or saved_without_code != current_without_code:
                raise ValueError("Checkpoint resume contract does not match the current run")
            self.resume_metadata = {
                "allow_code_change": True,
                "checkpoint": str(checkpoint),
                "source_code_sha": saved_code_sha,
                "current_code_sha": current_code_sha,
            }
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        if self.accelerator.scaler is not None and state.get("grad_scaler") is not None:
            self.accelerator.scaler.load_state_dict(state["grad_scaler"])
        self.global_step = int(state["global_step"])
        rank_states = state.get("rank_states")
        if not isinstance(rank_states, list) or len(rank_states) != self.accelerator.num_processes:
            raise ValueError("Checkpoint does not contain one state per current DDP rank")
        rank_state = rank_states[self.accelerator.process_index]
        self.epoch = int(rank_state["epoch"])
        self.record_offset = int(rank_state["record_offset"])
        self.consumed_records = int(rank_state["consumed_records"])
        random.setstate(rank_state["python_rng_state"])
        try:
            import numpy as np

            np.random.set_state(rank_state["numpy_rng_state"])
        except (ImportError, KeyError):
            pass
        torch.set_rng_state(rank_state["torch_rng_state"])
        if torch.cuda.is_available() and rank_state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(
                rank_state["cuda_rng_state"],
                device=self.accelerator.device,
            )
        if self.resume_metadata is None:
            self.resume_metadata = {
                "allow_code_change": False,
                "checkpoint": str(checkpoint),
            }
        if write_run_contract:
            self._write_run_contract()

    def redirect_strict_resume_probe(self, output_dir: str | Path) -> None:
        """Redirect a completed strict resume to a new, empty probe directory.

        This is deliberately a post-resume operation: checkpoint compatibility is
        checked against the original formal config before the sole permitted config
        change (``output_dir``) is applied.  It therefore cannot weaken the resume
        contract or mutate the formal run directory during a probe.
        """

        if self.resume_metadata is None:
            raise RuntimeError("A strict resume must complete before probe redirection")
        output_dir = Path(output_dir).expanduser().resolve()
        if output_dir == self.config.output_dir.resolve():
            raise ValueError("Resume probe output must differ from the formal output")
        if self.accelerator.is_main_process:
            if output_dir.exists() and any(output_dir.iterdir()):
                raise FileExistsError(f"Resume probe output is not empty: {output_dir}")
            output_dir.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()
        formal_config = self.config
        probe_config = formal_config.with_runtime_overrides(output_dir=output_dir)
        formal_raw = dict(formal_config.raw)
        probe_raw = dict(probe_config.raw)
        formal_output = formal_raw.pop("output_dir", None)
        probe_output = probe_raw.pop("output_dir", None)
        if formal_raw != probe_raw or formal_output == probe_output:
            raise ValueError("Resume probe may change output_dir and no other config field")
        self.config = probe_config
        self.resume_metadata = {
            **self.resume_metadata,
            "strict_resume_probe": True,
            "formal_config_sha256": formal_config.sha256,
            "formal_output_dir": str(formal_config.output_dir),
            "probe_output_dir": str(output_dir),
        }
        self._write_run_contract()
        self.accelerator.wait_for_everyone()

    def _capture_rank_state(self) -> dict[str, Any]:
        try:
            import numpy as np

            numpy_state = np.random.get_state()
        except ImportError:
            numpy_state = None
        return {
            "rank": self.accelerator.process_index,
            "epoch": self.epoch,
            "record_offset": self.record_offset,
            "consumed_records": self.consumed_records,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": numpy_state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state(self.accelerator.device)
                if torch.cuda.is_available()
                else None
            ),
        }

    def _save_trainer_state(self, path: Path, rank_states: list[dict[str, Any]]) -> None:
        if [state["rank"] for state in rank_states] != list(range(len(rank_states))):
            raise ValueError("DDP rank states are incomplete or out of order")
        state = {
            "version": 2,
            "contract": self._resume_contract(),
            "global_step": self.global_step,
            "rank_states": rank_states,
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "grad_scaler": (
                self.accelerator.scaler.state_dict()
                if self.accelerator.scaler is not None
                else None
            ),
        }
        partial = path.with_suffix(path.suffix + ".partial")
        torch.save(state, partial)
        partial.replace(path)

    def _resume_contract(self) -> dict[str, Any]:
        release = self.dataset.release if self.dataset is not None else self._load_dataset().release
        return {
            "route": self.config.route,
            "input_mode": self.config.input_mode,
            "backbone": self.config.backbone,
            "pretrained_model": self.config.pretrained_model,
            "pretrained_revision": self.config.pretrained_revision,
            "dataset_sources": [
                {"route": source.route, "dataset_dir": str(source.dataset_dir)}
                for source in self.config.dataset_sources
            ],
            "external_edit_sources": [
                {
                    "name": source.name,
                    "json_pattern": source.json_pattern,
                    "tar_index": str(source.tar_index),
                    "rows": source.rows,
                }
                for source in self.config.external_edit_sources
            ],
            "external_multi_sources": [
                {
                    "name": source.name,
                    "json_pattern": source.json_pattern,
                    "tar_index": str(source.tar_index),
                    "rows": source.rows,
                }
                for source in self.config.external_multi_sources
            ],
            "external_parquet_multi_sources": [
                {
                    "name": source.name,
                    "parquet_root": str(source.parquet_root),
                    "audit_index": str(source.audit_index),
                    "rows": source.rows,
                }
                for source in self.config.external_parquet_multi_sources
            ],
            "external_parquet_edit_sources": [
                {
                    "name": source.name,
                    "parquet_root": str(source.parquet_root),
                    "audit_index": str(source.audit_index),
                    "rows": source.rows,
                }
                for source in self.config.external_parquet_edit_sources
            ],
            "release_id": release.release_id,
            "content_root_sha256": release.content_root_sha256,
            "parent": self._parent_contract()
            if self.config.parent_checkpoint is not None
            else None,
            "seed": self.config.seed,
            "resolution": self.config.resolution,
            "train_rows": self.config.train_rows,
            "num_train_epochs": self.config.num_train_epochs,
            "expected_world_size": self.config.expected_world_size,
            "micro_batch_size": self.config.micro_batch_size,
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "learning_rate": self.config.learning_rate,
            "weight_decay": self.config.weight_decay,
            "lr_scheduler": self.config.lr_scheduler,
            "lr_warmup_steps": self.config.lr_warmup_steps,
            "max_train_steps": self.config.max_train_steps,
            "lora_rank": self.config.lora_rank,
            "lora_alpha": self.config.lora_alpha,
            "lora_target_modules": self.config.lora_target_modules,
            "condition_strategy": self.config.condition_strategy,
            "code_sha": _code_sha(),
            "config_sha256": self.config.sha256,
        }

    def _parent_contract(self) -> dict[str, Any]:
        checkpoint = self.config.parent_checkpoint
        if checkpoint is None:
            raise ValueError("This run has no parent checkpoint")
        card_path = checkpoint / "TEACHER_CARD.json"
        if not card_path.is_file():
            raise FileNotFoundError(card_path)
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if card.get("backbone") != self.config.backbone:
            raise ValueError("Parent checkpoint backbone does not match child")
        if self.config.route == "GENERAL-MI2I":
            expected_parent = ("GENERAL-I2I", "i2i")
        elif self.config.input_mode == "mi2i":
            expected_parent = ("GENERAL-MI2I", "mi2i")
        elif self.config.input_mode == "i2i":
            expected_parent = ("GENERAL-I2I", "i2i")
        else:
            raise ValueError(f"{self.config.route} cannot use a modality parent checkpoint")
        if (card.get("route"), card.get("input_mode")) != expected_parent:
            raise ValueError(
                f"{self.config.route} must start from the matching "
                f"{expected_parent[0]} parent"
            )
        expected_step = int(card.get("training", {}).get("max_train_steps", -1))
        if int(card.get("step", -2)) != expected_step:
            raise ValueError("Parent checkpoint is not the complete one-epoch endpoint")
        artifacts = card.get("artifacts") or {}
        bound: dict[str, Any] = {
            "checkpoint": str(checkpoint),
            "route": card["route"],
            "backbone": card["backbone"],
            "config_sha256": card.get("config_sha256"),
            "teacher_card_sha256": hashlib.sha256(card_path.read_bytes()).hexdigest(),
        }
        expected_artifacts = {
            "lora_sha256": checkpoint / "pytorch_lora_weights.safetensors",
        }
        if self.config.backbone == "sd35":
            expected_artifacts["edit_adapter_sha256"] = checkpoint / "EDIT_ADAPTER.safetensors"
        for key, path in expected_artifacts.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if artifacts.get(key) != digest:
                raise ValueError(f"Parent artifact hash mismatch: {path}")
            bound[key] = digest
        return bound

    @staticmethod
    def _load_lora_into_existing_adapter(base, checkpoint: Path) -> None:
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        lora_path = checkpoint / "pytorch_lora_weights.safetensors"
        if not lora_path.is_file():
            raise FileNotFoundError(lora_path)
        state = load_file(str(lora_path))
        prefix = "transformer."
        state = {key.removeprefix(prefix): value for key, value in state.items()}
        result = set_peft_model_state_dict(base, state, adapter_name="default")
        if getattr(result, "unexpected_keys", None):
            raise ValueError(f"Unexpected LoRA keys: {result.unexpected_keys[:5]}")
