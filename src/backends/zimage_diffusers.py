"""Z-Image Diffusers backend shared by all built-in OPD methods."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch

from src.backends.base import OPDBackend
from src.backends.edit_conditioning import (
    assert_state_sample_binding,
    is_teacher_bundle,
    load_teacher_bundle_lora,
    load_teacher_bundle_lora_average,
    pack_opd_edit_condition,
    prompt_record_mode,
    prompt_record_row,
    prompt_record_signature,
    student_initialization_sources,
    validate_fused_rl_bundle,
    validate_teacher_bundle,
)
from src.backends.model_io import (
    load_checkpoint_into_model,
    load_lora_file_into_model,
    resolve_dtype,
)
from src.backends.representations import forward_with_representations
from src.data import PromptRecord
from src.schedulers.flow_sde import flow_sde_step
from src.state import FieldPrediction, TrajectoryState
from src.teacher.edit_conditioning import (
    assert_zimage_omni_capability,
    encode_edit_condition,
    encode_zimage_omni_prompt,
)
from src.teacher.images import i2i_generation_geometry, prepare_generation_sample
from src.teacher.prompting import budget_edit_prompt

ZIMAGE_LORA_TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3")
_DEFAULT_DISTRIBUTED_TIMEOUT_SECONDS = 600.0


def _distributed_timeout_seconds(options: Mapping[str, Any]) -> float:
    raw_value = options.get(
        "distributed_timeout_seconds", _DEFAULT_DISTRIBUTED_TIMEOUT_SECONDS
    )
    try:
        seconds = float(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "distributed_timeout_seconds must be a positive finite number"
        ) from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(
            "distributed_timeout_seconds must be a positive finite number"
        )
    return seconds


def _build_accelerator(*, mixed_precision: str, timeout_seconds: float):
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs

    process_group = InitProcessGroupKwargs(
        timeout=timedelta(seconds=timeout_seconds)
    )
    return Accelerator(
        mixed_precision=mixed_precision,
        kwargs_handlers=[process_group],
    )


class ZImageDiffusersBackend(OPDBackend):
    """LoRA training adapter for Diffusers' ``ZImagePipeline``.

    Z-Image expects a list of variable-length caption embeddings and internally
    represents images as a singleton-frame video tensor. This adapter keeps
    those details behind the common field/trajectory interface.
    """

    def __init__(self, options: Mapping[str, Any]):
        self._options = dict(options)
        self._model_path = str(self._required("pretrained_model"))
        self._teachers_config = tuple(self._options.get("teachers", ()))
        self._rollout_steps = int(self._options.get("rollout_steps", 16))
        self._resolution = int(self._options.get("resolution", 512))
        self._mixed_precision = str(self._options.get("mixed_precision", "bf16"))
        self._distributed_timeout_seconds = _distributed_timeout_seconds(self._options)
        self._dtype = resolve_dtype(self._mixed_precision)
        self._dynamics = str(self._options.get("dynamics", "ode")).lower()
        self._noise_level = float(self._options.get("noise_level", 0.0))
        # DiffSynth's Z-Image convention is cfg=1 for the conditional field;
        # only values different from one require a conditional/unconditional
        # pair.  Keep that convention in the Diffusers adapter as well.
        self._student_guidance = float(
            self._options.get(
                "student_guidance_scale",
                self._options.get("guidance_scale", 1.0),
            )
        )
        self._teacher_guidance_scale = self._options.get("teacher_guidance_scale")
        if self._teacher_guidance_scale is not None:
            self._teacher_guidance_scale = float(self._teacher_guidance_scale)
        self._max_references = int(self._options.get("max_references", 10))
        self._representation_layers = tuple(
            sorted({int(index) for index in self._options.get("representation_layers", ())})
        )
        self._output_dir = Path(str(self._required("output_dir")))
        self._accelerator = None
        self._pipe = None
        self._student = None
        self._optimizer = None
        self._trainable_params: list[torch.nn.Parameter] = []
        self._teachers: dict[str, torch.nn.Module] = {}
        self._teacher_adapters: dict[str, str] = {}
        self._teacher_guidance: dict[str, float] = {}
        self._generator: torch.Generator | None = None
        self._vae_on_device = False
        self._omni_checked: set[int] = set()
        self._student_source_card: dict[str, Any] | None = None

    def prepare(self) -> None:
        self._validate_options()
        from diffusers import ZImagePipeline, ZImageTransformer2DModel
        from peft import LoraConfig, PeftModel

        self._accelerator = _build_accelerator(
            mixed_precision=self._mixed_precision,
            timeout_seconds=self._distributed_timeout_seconds,
        )
        device = self._accelerator.device
        self._generator = torch.Generator(device=device).manual_seed(
            int(self._options.get("seed", 2026)) + self._accelerator.process_index
        )
        self._pipe = ZImagePipeline.from_pretrained(self._model_path, torch_dtype=self._dtype)
        student = self._pipe.transformer
        student.requires_grad_(False)
        student_sources = student_initialization_sources(self._options)
        student_merge = str(
            self._options.get(
                "student_lora_merge",
                "mean" if len(student_sources) > 1 else "fused_dual",
            )
        ).lower()
        student_card = None
        student_cards: tuple[dict[str, Any], ...] = ()
        if student_sources and student_merge == "mean":
            if len(student_sources) < 2 or not all(
                is_teacher_bundle(path) for path in student_sources
            ):
                raise ValueError(
                    "student_lora_merge=mean requires at least two teacher bundles"
                )
            rank = int(self._options.get("lora_rank", 32))
            alpha = int(self._options.get("lora_alpha", 64))
            targets = self._options.get("lora_target_modules") or ZIMAGE_LORA_TARGET_MODULES
            student.add_adapter(
                LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    target_modules=list(targets),
                    init_lora_weights="gaussian",
                )
            )
            student_cards = load_teacher_bundle_lora_average(
                student,
                student_sources,
                backbone="zimage",
                target_rank=rank,
                target_alpha=alpha,
            )
            if bool(self._options.get("require_fused_dual_lora", False)):
                for card, path in zip(student_cards, student_sources):
                    validate_fused_rl_bundle(card, path)
            self._student_source_card = dict(student_cards[0])
            self._student_source_card["opd_initialization"] = {
                "sources": list(student_sources),
                "strategy": "equal_mean_of_fused_dual_lora_bundles",
                "target_rank": rank,
                "target_alpha": alpha,
                "rank_reduction": "effective_update_svd",
            }
        elif student_sources and student_merge in {"fused_dual", "single"}:
            if len(student_sources) != 1:
                raise ValueError(
                    f"student_lora_merge={student_merge} accepts exactly one bundle"
                )
            student_lora = student_sources[0]
            if is_teacher_bundle(student_lora):
                rank = int(self._options.get("lora_rank", 32))
                alpha = int(self._options.get("lora_alpha", 64))
                targets = self._options.get("lora_target_modules") or ZIMAGE_LORA_TARGET_MODULES
                student.add_adapter(
                    LoraConfig(
                        r=rank,
                        lora_alpha=alpha,
                        target_modules=list(targets),
                        init_lora_weights="gaussian",
                    )
                )
                student_card = load_teacher_bundle_lora(
                    student,
                    student_lora,
                    backbone="zimage",
                    target_rank=rank,
                    target_alpha=alpha,
                )
                if bool(self._options.get("require_fused_dual_lora", False)):
                    validate_fused_rl_bundle(student_card, student_lora)
                self._student_source_card = dict(student_card)
                self._student_source_card["opd_initialization"] = {
                    "sources": list(student_sources),
                    "strategy": (
                        "fused_dual_lora_bundle"
                        if student_merge == "fused_dual"
                        else "single_lora_bundle"
                    ),
                    "target_rank": rank,
                    "target_alpha": alpha,
                    "rank_reduction": "effective_update_svd",
                }
            else:
                student = PeftModel.from_pretrained(
                    student, str(student_lora), is_trainable=True
                )
        else:
            if student_sources:
                raise ValueError(
                    "student_lora_merge must be fused_dual, single, or mean"
                )
            rank = int(self._options.get("lora_rank", 32))
            alpha = int(self._options.get("lora_alpha", 64))
            targets = self._options.get("lora_target_modules") or ZIMAGE_LORA_TARGET_MODULES
            student.add_adapter(
                LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    target_modules=list(targets),
                    init_lora_weights="gaussian",
                )
            )
        if bool(self._options.get("gradient_checkpointing", True)) and hasattr(
            student, "enable_gradient_checkpointing"
        ):
            student.enable_gradient_checkpointing()

        self._pipe.text_encoder.requires_grad_(False).eval().to(device)
        self._pipe.vae.requires_grad_(False).eval().to("cpu")
        self._teachers = {}
        self._teacher_adapters = {}
        self._teacher_guidance = {}
        shared_configs: list[tuple[Mapping[str, Any], str]] = []
        for config in self._teachers_config:
            checkpoint = config.get("base_ckpt")
            bundle = config.get("teacher_bundle") or config.get("bundle")
            if bundle is None and is_teacher_bundle(checkpoint):
                bundle, checkpoint = checkpoint, None
            if checkpoint not in (None, "") or not is_teacher_bundle(bundle):
                shared_configs = []
                break
            shared_configs.append((config, str(bundle)))

        # Formal multi-route Z-Image runs use several LoRA teachers on the same
        # frozen base. Keep one transformer and switch named adapters instead
        # of allocating a full transformer per route; the latter exceeds 80 GB
        # during conditioned backward in TIM.
        if len(shared_configs) == len(self._teachers_config):
            shared_teacher = ZImageTransformer2DModel.from_pretrained(
                self._model_path, subfolder="transformer", torch_dtype=self._dtype
            )
            for config, bundle in shared_configs:
                name = str(config["name"])
                rank = int(config.get("lora_rank", self._options.get("lora_rank", 32)))
                alpha = int(config.get("lora_alpha", self._options.get("lora_alpha", 64)))
                targets = config.get("lora_target_modules") or self._options.get(
                    "lora_target_modules"
                ) or ZIMAGE_LORA_TARGET_MODULES
                shared_teacher.add_adapter(
                    LoraConfig(
                        r=rank,
                        lora_alpha=alpha,
                        target_modules=list(targets),
                        init_lora_weights="gaussian",
                    ),
                    adapter_name=name,
                )
                load_teacher_bundle_lora(
                    shared_teacher,
                    bundle,
                    backbone="zimage",
                    adapter_name=name,
                )
                self._teacher_adapters[name] = name
                teacher_guidance = config.get("guidance_scale")
                if teacher_guidance is None:
                    teacher_guidance = (
                        self._teacher_guidance_scale
                        if self._teacher_guidance_scale is not None
                        else self._student_guidance
                    )
                self._teacher_guidance[name] = float(teacher_guidance)
            shared_teacher = shared_teacher.to(device).eval().requires_grad_(False)
            self._teachers = {
                str(config["name"]): shared_teacher for config, _bundle in shared_configs
            }
        else:
            self._prepare_independent_teachers(
                ZImageTransformer2DModel=ZImageTransformer2DModel,
                LoraConfig=LoraConfig,
                PeftModel=PeftModel,
                device=device,
            )

        self._trainable_params = [
            parameter for parameter in student.parameters() if parameter.requires_grad
        ]
        if not self._trainable_params:
            raise RuntimeError("Z-Image student has no trainable parameters")
        self._optimizer = torch.optim.AdamW(
            self._trainable_params,
            lr=float(self._options.get("learning_rate", 1.0e-4)),
            weight_decay=float(self._options.get("weight_decay", 0.0)),
        )
        self._student, self._optimizer = self._accelerator.prepare(student, self._optimizer)
        self._pipe.transformer = self._accelerator.unwrap_model(self._student)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_independent_teachers(
        self,
        *,
        ZImageTransformer2DModel,
        LoraConfig,
        PeftModel,
        device: torch.device,
    ) -> None:
        for config in self._teachers_config:
            name = str(config["name"])
            checkpoint = config.get("base_ckpt")
            bundle = config.get("teacher_bundle") or config.get("bundle")
            if bundle is None and is_teacher_bundle(checkpoint):
                bundle, checkpoint = checkpoint, None
            lora_path = config.get("lora_dir") or config.get("lora_path") or bundle
            if lora_path is not None and is_teacher_bundle(lora_path):
                bundle = lora_path
            if checkpoint and Path(str(checkpoint)).is_dir():
                try:
                    teacher = ZImageTransformer2DModel.from_pretrained(
                        str(checkpoint), torch_dtype=self._dtype
                    )
                except (OSError, ValueError):
                    teacher = ZImageTransformer2DModel.from_pretrained(
                        str(checkpoint), subfolder="transformer", torch_dtype=self._dtype
                    )
            else:
                teacher = ZImageTransformer2DModel.from_pretrained(
                    self._model_path, subfolder="transformer", torch_dtype=self._dtype
                )
                if checkpoint:
                    load_checkpoint_into_model(teacher, str(checkpoint))
            if lora_path:
                if bundle is not None:
                    rank = int(config.get("lora_rank", self._options.get("lora_rank", 32)))
                    alpha = int(config.get("lora_alpha", self._options.get("lora_alpha", 64)))
                    targets = config.get("lora_target_modules") or self._options.get(
                        "lora_target_modules"
                    ) or ZIMAGE_LORA_TARGET_MODULES
                    teacher.add_adapter(
                        LoraConfig(
                            r=rank,
                            lora_alpha=alpha,
                            target_modules=list(targets),
                            init_lora_weights="gaussian",
                        )
                    )
                    load_teacher_bundle_lora(teacher, bundle, backbone="zimage")
                elif Path(str(lora_path)).is_dir():
                    teacher = PeftModel.from_pretrained(
                        teacher, str(lora_path), is_trainable=False
                    ).merge_and_unload()
                else:
                    load_lora_file_into_model(
                        teacher,
                        str(lora_path),
                        rank=(
                            int(config["lora_rank"])
                            if config.get("lora_rank") is not None
                            else None
                        ),
                        alpha=(
                            int(config["lora_alpha"])
                            if config.get("lora_alpha") is not None
                            else None
                        ),
                        target_modules=(
                            config.get("lora_target_modules") or ZIMAGE_LORA_TARGET_MODULES
                        ),
                    )
            self._teachers[name] = teacher.to(device).eval().requires_grad_(False)
            teacher_guidance = config.get("guidance_scale")
            if teacher_guidance is None:
                teacher_guidance = (
                    self._teacher_guidance_scale
                    if self._teacher_guidance_scale is not None
                    else self._student_guidance
                )
            self._teacher_guidance[name] = float(teacher_guidance)

    @torch.no_grad()
    def rollout(self, sample: PromptRecord) -> tuple[TrajectoryState, ...]:
        row = prompt_record_row(sample)
        geometry = i2i_generation_geometry(row)
        height, width = (
            geometry.model_height_width
            if geometry is not None
            else (self._resolution, self._resolution)
        )
        batch, encoded = self._encode_conditions(sample)
        embeds = self._encode_prompt(sample.prompt, batch=batch)
        timesteps, sigmas = self._schedule(height, width)
        raw_student = self._accelerator.unwrap_model(self._student)
        latents = self._pipe.prepare_latents(
            1,
            int(raw_student.config.in_channels),
            height,
            width,
            torch.float32,
            self._accelerator.device,
            self._generator,
        )
        if batch is not None and encoded is not None:
            packed = pack_opd_edit_condition(
                batch,
                encoded,
                latents,
                backbone="zimage",
                patch_size=2,
            )
            embeds = {
                **embeds,
                "condition_latents": packed.condition_latents,
                "image_noise_mask": packed.image_noise_mask,
                "token_offsets": packed.token_offsets,
            }
        embeds["condition_signature"] = prompt_record_signature(sample)
        states: list[TrajectoryState] = []
        for index in range(self._rollout_steps):
            sigma = sigmas[index].float()
            sigma_next = sigmas[index + 1].float()
            delta_t = float((sigma_next - sigma).item())
            velocity = self._velocity(
                raw_student, latents, timesteps[index], embeds, self._student_guidance
            )
            if self._dynamics == "flow_sde":
                transition = flow_sde_step(
                    velocity,
                    latents,
                    sigma,
                    sigma_next,
                    self._noise_level,
                    sigma_max_fallback=sigmas[min(1, len(sigmas) - 1)],
                    generator=self._generator,
                )
                next_latents = transition.sample
                variance = transition.variance
                extras = {
                    **embeds,
                    "sigma": sigma,
                    "sigma_next": sigma_next,
                    "sigma_max_fallback": sigmas[min(1, len(sigmas) - 1)],
                    "old_log_prob": transition.log_prob.detach(),
                    "noise_scale_squared": transition.noise_scale_squared.detach(),
                }
            else:
                next_latents = latents + delta_t * velocity
                variance = None
                extras = {
                    **embeds,
                    "sigma": sigma,
                    "sigma_next": sigma_next,
                    "sigma_max_fallback": sigmas[min(1, len(sigmas) - 1)],
                    "old_log_prob": torch.zeros(latents.shape[0], device=latents.device),
                    "noise_scale_squared": None,
                }
            states.append(
                TrajectoryState(
                    latents=latents.detach().clone(),
                    next_latents=next_latents.detach().clone(),
                    timestep=timesteps[index].detach().clone(),
                    step_index=index,
                    delta_t=delta_t,
                    transition_variance=variance,
                    extras=extras,
                )
            )
            latents = next_latents
        return tuple(states)

    def student_field(self, state: TrajectoryState, sample: PromptRecord) -> FieldPrediction:
        assert_state_sample_binding(state.extras, sample)
        velocity, representations = self._field_velocity(
            self._student,
            state.latents,
            state.timestep,
            state.extras,
            self._student_guidance,
        )
        return self._prediction(velocity, state, representations)

    def teacher_field(
        self, teacher: str, state: TrajectoryState, sample: PromptRecord
    ) -> FieldPrediction:
        assert_state_sample_binding(state.extras, sample)
        if teacher not in self._teachers:
            raise KeyError(f"Unknown Z-Image teacher {teacher!r}")
        model = self._teachers[teacher]
        adapter_name = self._teacher_adapters.get(teacher)
        if adapter_name is not None:
            model.set_adapter(adapter_name)
        with torch.no_grad():
            velocity, representations = self._field_velocity(
                model,
                state.latents,
                state.timestep,
                state.extras,
                self._teacher_guidance[teacher],
            )
        return self._prediction(velocity.detach(), state, representations)

    def backward(self, loss: torch.Tensor) -> None:
        self._accelerator.backward(loss)

    def optimizer_step(self) -> None:
        clip = float(self._options.get("gradient_clip", 1.0))
        if clip > 0:
            self._accelerator.clip_grad_norm_(self._trainable_params, clip)
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)

    @property
    def process_index(self) -> int:
        return int(self._accelerator.process_index) if self._accelerator is not None else 0

    @property
    def num_processes(self) -> int:
        return int(self._accelerator.num_processes) if self._accelerator is not None else 1

    @property
    def is_main_process(self) -> bool:
        return bool(self._accelerator.is_main_process) if self._accelerator is not None else True

    def gradient_sync_context(self, *, sync: bool):
        if self._accelerator is None or sync:
            from contextlib import nullcontext

            return nullcontext()
        return self._accelerator.no_sync(self._student)

    def wait_for_everyone(self) -> None:
        if self._accelerator is not None:
            self._accelerator.wait_for_everyone()

    def synchronize_training(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(self._accelerator.device)

    def max_training_seconds(self, seconds: float) -> float:
        if self.num_processes <= 1:
            return float(seconds)
        import torch.distributed as dist

        value = torch.tensor(
            float(seconds), dtype=torch.float64, device=self._accelerator.device
        )
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return float(value.item())

    def training_hardware(self):
        model = (
            torch.cuda.get_device_name(self._accelerator.device)
            if torch.cuda.is_available()
            else None
        )
        return {"gpu_count": self.num_processes, "gpu_model": model}

    def save(
        self,
        step: int,
        *,
        final: bool = False,
        checkpoint_name: str | None = None,
        training_state=None,
    ) -> None:
        from diffusers import ZImagePipeline
        from peft.utils import get_peft_model_state_dict

        self._accelerator.wait_for_everyone()
        local_state = {
            "process_index": self.process_index,
            "generator_state": self._generator.get_state().cpu(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state(self._accelerator.device).cpu()
                if torch.cuda.is_available()
                else None
            ),
        }
        if self.num_processes > 1:
            import torch.distributed as dist

            rank_states: list[dict[str, Any] | None] = [None] * self.num_processes
            dist.all_gather_object(rank_states, local_state)
        else:
            rank_states = [local_state]
        if not self._accelerator.is_main_process:
            return
        if final and checkpoint_name is not None:
            raise ValueError("A final checkpoint cannot have a custom name")
        output = self._output_dir / (
            "final" if final else checkpoint_name or f"step-{step}"
        )
        student = self._accelerator.unwrap_model(self._student)
        output.mkdir(parents=True, exist_ok=True)
        ZImagePipeline.save_lora_weights(
            output,
            transformer_lora_layers=get_peft_model_state_dict(student),
        )
        lora_path = output / "pytorch_lora_weights.safetensors"
        if not lora_path.is_file():
            raise FileNotFoundError(lora_path)
        state_path = output / "TRAINING_STATE.pt"
        torch.save(
            {
                "version": 1,
                "step": step,
                "world_size": self.num_processes,
                "optimizer": self._optimizer.state_dict(),
                "rank_states": [state for state in rank_states if state is not None],
                "engine": dict(training_state or {}),
            },
            state_path,
        )
        source = dict(self._student_source_card or {})
        source_judge_rl = source.pop("judge_rl", None)
        source["input_mode"] = str(self._options.get("input_mode", "t2i"))
        if self._options.get("checkpoint_route") not in (None, ""):
            source["route"] = str(self._options["checkpoint_route"])
        current_rank = int(self._options.get("lora_rank", 32))
        current_alpha = int(self._options.get("lora_alpha", 64))
        if current_rank <= 0 or current_alpha <= 0:
            raise ValueError("OPD checkpoint adapter rank and alpha must be positive")
        initialization_sources = list(student_initialization_sources(self._options))
        raw_initialization = source.get("opd_initialization")
        if raw_initialization is not None and not isinstance(
            raw_initialization, Mapping
        ):
            raise TypeError("OPD initialization provenance must be a mapping")
        initialization = dict(raw_initialization or {})
        if initialization_sources:
            initialization["sources"] = initialization_sources
        else:
            initialization.setdefault("sources", [])
        initialization.setdefault(
            "strategy", str(self._options.get("student_lora_merge", "fresh"))
        )
        initialization.update(
            target_rank=current_rank,
            target_alpha=current_alpha,
        )
        source["opd_initialization"] = initialization
        opd = {
            "method": str(self._options.get("method_name", "")),
            "method_options": dict(self._options.get("method_options") or {}),
            "query_bias": str(
                (self._options.get("method_options") or {}).get("query_bias", "low_t")
            ),
            "roles": dict(self._options.get("role_contract") or {}),
            "run_contract": dict(self._options.get("run_contract") or {}),
            "data_contract": dict(self._options.get("data_contract") or {}),
            "student_initialization": {
                "strategy": str(self._options.get("student_lora_merge", "fresh")),
                "sources": initialization_sources,
                "require_fused_dual_lora": bool(
                    self._options.get("require_fused_dual_lora", False)
                ),
            },
            "current_adapter": {
                "rank": current_rank,
                "alpha": current_alpha,
            },
            "rollout_steps": self._rollout_steps,
            "guidance_scale": self._student_guidance,
            "final": final,
        }
        if source_judge_rl is not None:
            opd["initialization_provenance"] = {
                "sources": list(initialization.get("sources", ())),
                "judge_rl": source_judge_rl,
            }
        source.update(
            {
                "format": "rethinkopd-task-teacher-lora-v3",
                "backbone": "zimage",
                "base_model": self._model_path,
                "seed": int(self._options.get("seed", 2026)),
                "step": step,
                "artifacts": {
                    "lora_sha256": hashlib.sha256(lora_path.read_bytes()).hexdigest(),
                    "training_state_sha256": hashlib.sha256(
                        state_path.read_bytes()
                    ).hexdigest(),
                },
                "opd": opd,
            }
        )
        (output / "TEACHER_CARD.json").write_text(
            json.dumps(source, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def resume(self, checkpoint: str) -> Mapping[str, Any]:
        root = Path(checkpoint)
        card = validate_teacher_bundle(root, backbone="zimage")
        state_path = root / "TRAINING_STATE.pt"
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        expected_state_sha = (card.get("artifacts") or {}).get("training_state_sha256")
        actual_state_sha = hashlib.sha256(state_path.read_bytes()).hexdigest()
        if expected_state_sha != actual_state_sha:
            raise ValueError("Formal OPD training-state hash mismatch")
        raw = self._accelerator.unwrap_model(self._student)
        load_teacher_bundle_lora(raw, root, backbone="zimage")
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(state_path, map_location="cpu")
        if state.get("version") != 1:
            raise ValueError("Unsupported formal OPD training-state version")
        if int(state.get("world_size", -1)) != self.num_processes:
            raise ValueError("Formal OPD resume requires the original world size")
        if int(state.get("step", -1)) <= 0:
            raise ValueError("Formal OPD resume checkpoint has an invalid step")
        rank_states = state.get("rank_states")
        if not isinstance(rank_states, list) or len(rank_states) != self.num_processes:
            raise ValueError("Formal OPD checkpoint lacks one RNG state per rank")
        local = rank_states[self.process_index]
        if int(local.get("process_index", -1)) != self.process_index:
            raise ValueError("Formal OPD rank-state order is invalid")
        self._optimizer.load_state_dict(state["optimizer"])
        self._generator.set_state(local["generator_state"])
        random.setstate(local["python_rng_state"])
        torch.set_rng_state(local["torch_rng_state"])
        if torch.cuda.is_available() and local.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(
                local["cuda_rng_state"], device=self._accelerator.device
            )
        return dict(state.get("engine") or {})

    def close(self) -> None:
        self._teachers = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _encode_prompt(self, prompt: str, *, batch=None) -> dict[str, Any]:
        do_cfg = self._student_guidance != 1.0 or any(
            scale != 1.0 for scale in self._teacher_guidance.values()
        )
        max_sequence_length = int(self._options.get("max_sequence_length", 512))
        if batch is None:
            positive, negative = self._pipe.encode_prompt(
                prompt=[prompt],
                negative_prompt=[""],
                do_classifier_free_guidance=do_cfg,
                device=self._accelerator.device,
                max_sequence_length=max_sequence_length,
            )
        else:
            budget = budget_edit_prompt(
                batch.instruction,
                batch.reference_roles,
                ((self._pipe.tokenizer, max_sequence_length - 32),),
            )
            positive = encode_zimage_omni_prompt(
                self._pipe,
                budget.text,
                num_condition_images=len(batch.condition_images),
                device=self._accelerator.device,
                max_sequence_length=max_sequence_length,
            )
            negative = (
                encode_zimage_omni_prompt(
                    self._pipe,
                    "",
                    num_condition_images=len(batch.condition_images),
                    device=self._accelerator.device,
                    max_sequence_length=max_sequence_length,
                )
                if do_cfg
                else None
            )
        return {"positive": positive, "negative": negative}

    @torch.no_grad()
    def _encode_conditions(self, sample: PromptRecord):
        if prompt_record_mode(sample) == "t2i":
            return None, None
        self._assert_omni_model(self._accelerator.unwrap_model(self._student))
        for teacher in self._teachers.values():
            self._assert_omni_model(teacher)
        if not self._vae_on_device:
            self._pipe.vae.to(self._accelerator.device)
            self._vae_on_device = True
        batch = prepare_generation_sample(
            prompt_record_row(sample), self._resolution, self._max_references
        )
        encoded = encode_edit_condition(
            self._pipe.vae,
            batch,
            device=self._accelerator.device,
            dtype=self._dtype,
            target_sample=False,
        )
        return batch, encoded

    def _assert_omni_model(self, model) -> None:
        candidate = model
        base_model = getattr(candidate, "base_model", None)
        wrapped = getattr(base_model, "model", None)
        if isinstance(wrapped, torch.nn.Module):
            candidate = wrapped
        identity = id(candidate)
        if identity not in self._omni_checked:
            assert_zimage_omni_capability(candidate)
            self._omni_checked.add(identity)

    def _schedule(self, height: int | None = None, width: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        scheduler = self._pipe.scheduler
        height = self._resolution if height is None else int(height)
        width = self._resolution if width is None else int(width)
        latent_height = height // int(self._pipe.vae_scale_factor)
        latent_width = width // int(self._pipe.vae_scale_factor)
        image_seq_len = (latent_height // 2) * (latent_width // 2)
        config = scheduler.config
        base_len = int(config.get("base_image_seq_len", 256))
        max_len = int(config.get("max_image_seq_len", 4096))
        base_shift = float(config.get("base_shift", 0.5))
        max_shift = float(config.get("max_shift", 1.15))
        slope = (max_shift - base_shift) / (max_len - base_len)
        mu = image_seq_len * slope + base_shift - slope * base_len
        scheduler.sigma_min = 0.0
        # Z-Image's pipeline sets ``sigma_min=0`` and includes a t=0 model call
        # followed by an appended terminal sigma=0. That final 0 -> 0 pair is a
        # no-op and is invalid for Flow-SDE. Request one extra scheduler point,
        # then keep exactly ``rollout_steps`` strictly decreasing transitions.
        scheduler.set_timesteps(self._rollout_steps + 1, device=self._accelerator.device, mu=mu)
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(0)
        timesteps = scheduler.timesteps[: self._rollout_steps]
        sigmas = scheduler.sigmas[: self._rollout_steps + 1].to(self._accelerator.device)
        if torch.any(sigmas[1:] >= sigmas[:-1]):
            raise ValueError(
                "Z-Image scheduler did not provide enough strictly decreasing transitions"
            )
        return timesteps, sigmas

    def _velocity(
        self,
        model,
        latents,
        timestep,
        embeds,
        guidance_scale: float,
        *,
        capture_representations: bool = False,
    ):
        positive = embeds["positive"]
        negative = embeds["negative"]
        conditions = tuple(embeds.get("condition_latents") or ())
        # Real rollouts encode the negative branch whenever scale != 1.  Keep
        # direct legacy callers that omit it on the conditional path instead
        # of turning a scale=0 probe into an unrelated hard failure.
        apply_cfg = guidance_scale != 1.0 and negative is not None
        if apply_cfg:
            model_latents = latents.repeat(2, 1, 1, 1)
            model_embeds = positive + negative
        else:
            model_latents = latents
            model_embeds = positive
        normalized_timestep = (1000 - timestep.expand(model_latents.shape[0])) / 1000
        targets = list(model_latents.to(self._dtype).unsqueeze(2).unbind(dim=0))
        if conditions:
            condition_frames = [latent.squeeze(0).unsqueeze(1) for latent in conditions]
            model_input = [condition_frames + [target] for target in targets]
            image_noise_mask = [list(embeds["image_noise_mask"])] * len(targets)
        else:
            model_input = targets
            image_noise_mask = None
        result, representations = forward_with_representations(
            model,
            self._representation_layers if capture_representations else (),
            lambda: (
                model(
                    x=model_input,
                    t=normalized_timestep,
                    cap_feats=model_embeds,
                    siglip_feats=[None] * len(targets),
                    image_noise_mask=image_noise_mask,
                    return_dict=False,
                )
                if conditions
                else model(
                    model_input,
                    normalized_timestep,
                    model_embeds,
                    return_dict=False,
                )
            ),
        )
        outputs = result[0]
        stacked_outputs = torch.stack([item.float() for item in outputs]).squeeze(2)
        if stacked_outputs.shape != model_latents.shape:
            raise RuntimeError(
                "Z-Image conditioned field must return only target segments: "
                f"{tuple(stacked_outputs.shape)} != {tuple(model_latents.shape)}"
            )
        if apply_cfg:
            batch = latents.shape[0]
            positive_out = stacked_outputs[:batch]
            negative_out = stacked_outputs[batch:]
            output = negative_out + guidance_scale * (positive_out - negative_out)
            guided_representations = {}
            for key, representation in representations.items():
                positive_representation = representation[:batch]
                negative_representation = representation[batch:]
                if positive_representation.shape != negative_representation.shape:
                    raise ValueError(
                        f"Z-Image CFG representation split failed at {key!r}: "
                        f"shape={tuple(representation.shape)} batch={batch}"
                    )
                guided_representations[key] = negative_representation + guidance_scale * (
                    positive_representation - negative_representation
                )
        else:
            output = stacked_outputs
            guided_representations = representations
        velocity = -output
        if not capture_representations:
            return velocity
        return velocity, guided_representations

    def _field_velocity(self, model, latents, timestep, embeds, guidance_scale: float):
        if not self._representation_layers:
            return self._velocity(model, latents, timestep, embeds, guidance_scale), {}
        return self._velocity(
            model,
            latents,
            timestep,
            embeds,
            guidance_scale,
            capture_representations=True,
        )

    def _prediction(
        self,
        velocity: torch.Tensor,
        state: TrajectoryState,
        representations: Mapping[str, torch.Tensor] | None = None,
    ) -> FieldPrediction:
        if self._dynamics == "flow_sde":
            extras = state.extras or {}
            transition = flow_sde_step(
                velocity,
                state.latents,
                extras["sigma"],
                extras["sigma_next"],
                self._noise_level,
                sigma_max_fallback=extras["sigma_max_fallback"],
                noise=torch.zeros_like(state.latents),
            )
            return FieldPrediction(
                velocity=velocity,
                transition_mean=transition.mean,
                transition_variance=transition.variance,
                representations=representations,
            )
        return FieldPrediction(
            velocity=velocity,
            transition_mean=state.latents + state.delta_t * velocity,
            transition_variance=None,
            representations=representations,
        )

    def _validate_options(self) -> None:
        if self._dynamics not in {"ode", "flow_sde"}:
            raise ValueError("Z-Image dynamics must be ode or flow_sde")
        if self._dynamics == "flow_sde" and self._noise_level <= 0:
            raise ValueError("flow_sde dynamics requires noise_level > 0")
        if not self._teachers_config:
            raise ValueError("Z-Image backend requires at least one teacher")
        if not 1 <= self._max_references <= 10:
            raise ValueError("Z-Image max_references must be in [1, 10]")

    def _required(self, key: str) -> Any:
        value = self._options.get(key)
        if value in (None, ""):
            raise ValueError(f"Z-Image backend requires option {key!r}")
        return value
