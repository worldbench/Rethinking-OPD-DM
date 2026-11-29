"""Distributed conditioned DiffusionNFT runner.

The implementation deliberately keeps only the final clean latent.  The frozen
specialist adapter remains active in all three model states; a second, zero-output
LoRA is swapped between current/old snapshots for the RL delta.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import itertools
import json
import math
import textwrap
import time
from collections.abc import Iterator
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from src.data.manifest import file_sha256
from src.rl.checkpoint import (
    capture_rng_state,
    code_bundle_sha256,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint_atomic,
)
from src.rl.config import T2I_CONDITION_POOL_ADAPTER, RLConfig
from src.rl.data import GroupSampler
from src.rl.nft import (
    RunningMoments,
    group_optimality,
    nft_loss,
    official_current_policy_ema_decay,
    official_global_advantages,
    official_old_policy_decay,
    soft_update_,
)
from src.rl.reward_client import (
    GROUP_SCHEMA_VERSION,
    GROUP_SIZE,
    MAX_GROUP_IMAGES,
    RewardClient,
    candidate_order_sha256,
)
from src.teacher.config import load_teacher_config
from src.teacher.edit_conditioning import (
    SD35EditTransformer,
    encode_edit_condition,
    encode_zimage_omni_prompt,
    pack_edit_condition,
)
from src.teacher.generator import TeacherGenerator, checkpoint_bundle_sha256
from src.teacher.images import prepare_generation_sample
from src.teacher.prompting import budget_edit_prompt


def _tensor_data_url(tensor: Tensor) -> tuple[str, str]:
    from PIL import Image

    value = tensor.detach().float().squeeze(0).clamp(-1, 1)
    value = ((value + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    image = Image.fromarray(value)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = buffer.getvalue()
    return "data:image/png;base64," + base64.b64encode(payload).decode(), hashlib.sha256(
        payload
    ).hexdigest()


def _pil_data_url(image) -> tuple[str, str]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = buffer.getvalue()
    return "data:image/png;base64," + base64.b64encode(payload).decode(), hashlib.sha256(
        payload
    ).hexdigest()


def candidate_grid_data_url(
    candidates: list[tuple[str, str]],
) -> tuple[str, str]:
    """Create one deterministic 0..5 labeled grid for direct group comparison."""

    from PIL import Image, ImageDraw, ImageFont, ImageOps

    if len(candidates) != GROUP_SIZE:
        raise ValueError(f"candidate grid requires exactly {GROUP_SIZE} images")
    tile = 256
    label_height = 40
    columns = 3
    rows = 2
    canvas = Image.new("RGB", (columns * tile, rows * (tile + label_height)), "white")
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    font = (
        ImageFont.truetype(str(font_path), 24) if font_path.is_file() else ImageFont.load_default()
    )
    draw = ImageDraw.Draw(canvas)
    for index, (data_url, digest) in enumerate(candidates):
        if len(digest) != 64:
            raise ValueError("candidate grid input requires SHA-256 identities")
        encoded = data_url.split(",", 1)
        if len(encoded) != 2 or ";base64" not in encoded[0]:
            raise ValueError("candidate grid input must use a base64 data URL")
        payload = base64.b64decode(encoded[1], validate=True)
        with Image.open(io.BytesIO(payload)) as source:
            image = ImageOps.fit(source.convert("RGB"), (tile, tile))
        left = (index % columns) * tile
        top = (index // columns) * (tile + label_height)
        draw.rectangle((left, top, left + tile - 1, top + label_height - 1), fill="black")
        draw.text((left + 10, top + 6), f"CANDIDATE {index}", fill="white", font=font)
        canvas.paste(image, (left, top + label_height))
        draw.rectangle(
            (left, top, left + tile - 1, top + tile + label_height - 1),
            outline="white",
            width=3,
        )
        image.close()
    output = io.BytesIO()
    canvas.save(output, format="PNG")
    canvas.close()
    payload = output.getvalue()
    return "data:image/png;base64," + base64.b64encode(payload).decode(), hashlib.sha256(
        payload
    ).hexdigest()


def build_reward_group_request(
    *,
    route: str,
    rubric_version: str,
    instruction: str,
    condition_images: list[dict[str, str]],
    candidates: list[tuple[str, str]],
) -> dict[str, Any]:
    grid_url, grid_hash = candidate_grid_data_url(candidates)
    ordered_candidates = [
        {"index": index, "sha256": digest} for index, (_, digest) in enumerate(candidates)
    ]
    images = [
        *condition_images,
        {"role": "candidate_grid", "sha256": grid_hash, "data_url": grid_url},
    ]
    if len(images) > MAX_GROUP_IMAGES:
        raise ValueError(f"reward group has {len(images)} images, limit is {MAX_GROUP_IMAGES}")
    return {
        "schema_version": GROUP_SCHEMA_VERSION,
        "route": route,
        "rubric_version": rubric_version,
        "instruction": instruction,
        "images": images,
        "candidates": ordered_candidates,
        "candidate_order_sha256": candidate_order_sha256(ordered_candidates),
    }


def _tensor_pil(tensor: Tensor):
    from PIL import Image

    value = tensor.detach().float().squeeze(0).clamp(-1, 1)
    value = ((value + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(value)


def _condition_id(row: dict[str, Any], index: int) -> str:
    for key in ("sample_id", "id", "uid"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    immutable = {
        "route": row.get("route"),
        "prompt": row.get("prompt"),
        "index": index,
    }
    return hashlib.sha256(
        json.dumps(immutable, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _condition_json_value(value: Any) -> Any:
    """Canonicalize a loaded condition without embedding large image bytes."""

    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _condition_json_value(getattr(value, field.name)) for field in fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _condition_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_condition_json_value(item) for item in value]
    if isinstance(value, bytes):
        return {
            "bytes_sha256": hashlib.sha256(value).hexdigest(),
            "size": len(value),
        }
    if isinstance(value, Path):
        return value.as_posix()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported condition value for provenance: {type(value).__name__}")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            _condition_json_value(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def stratified_scheduler_points(
    timesteps: Tensor,
    sigmas: Tensor,
    *,
    count: int,
    minimum: float,
    maximum: float,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Draw one discrete schedule point per disjoint training-time stratum.

    Stratify the integer indices, not continuous fractions later rounded down:
    neighboring continuous strata can otherwise map to the same integer point
    even with a full 1000-point schedule. Each half-open bin contains exactly
    the grid fractions in that original stratum; gather timestep/sigma together.
    """

    if count <= 0:
        raise ValueError("stratified timestep count must be positive")
    if not 0 < minimum < maximum < 1:
        raise ValueError("stratified timestep bounds must lie strictly inside (0, 1)")
    if timesteps.ndim != 1 or sigmas.ndim != 1:
        raise ValueError("scheduler timesteps and sigmas must be one-dimensional")
    if len(timesteps) == 0 or len(sigmas) < len(timesteps):
        raise ValueError("scheduler must provide one sigma per timestep")
    scale = len(timesteps) - 1
    width = (maximum - minimum) / count
    edges = [math.ceil((minimum + index * width) * scale) for index in range(count)]
    edges.append(math.ceil(maximum * scale))
    bin_sizes = [right - left for left, right in itertools.pairwise(edges)]
    if any(size <= 0 for size in bin_sizes):
        raise RuntimeError("scheduler is too short for unique stratified timesteps")
    jitter = torch.rand(count, generator=generator, device=device)
    starts = torch.tensor(edges[:-1], device=device, dtype=torch.long)
    sizes = torch.tensor(bin_sizes, device=device, dtype=torch.long)
    indices = starts + (jitter.double() * sizes).long()
    fractions = indices.double() / scale
    return timesteps.to(device)[indices], sigmas.to(device)[indices], fractions


def frozen_training_schedule(scheduler: Any) -> tuple[Tensor, Tensor]:
    """Snapshot the full training schedule before inference mutates a scheduler.

    Diffusers pipelines call ``set_timesteps`` during sampling.  Keeping the
    directional-loss schedule as detached clones makes it independent of that
    mutable inference state across groups and updates.
    """

    timesteps = scheduler.timesteps
    sigmas = scheduler.sigmas
    if not isinstance(timesteps, Tensor) or not isinstance(sigmas, Tensor):
        raise TypeError("scheduler timesteps and sigmas must be tensors")
    if timesteps.ndim != 1 or sigmas.ndim != 1:
        raise ValueError("scheduler timesteps and sigmas must be one-dimensional")
    if len(timesteps) == 0 or len(sigmas) < len(timesteps):
        raise ValueError("scheduler must provide one sigma per timestep")
    return timesteps.detach().clone(), sigmas.detach().clone()


def accumulation_scale(conditions: int, timesteps_per_sample: int) -> float:
    if conditions <= 0 or timesteps_per_sample <= 0:
        raise ValueError("loss accumulation dimensions must be positive")
    return 1.0 / (conditions * timesteps_per_sample)


def tensor_state_sha256(state: dict[str, Tensor]) -> str:
    if not state:
        raise ValueError("cannot hash an empty tensor state")
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, Tensor) or not torch.isfinite(value).all():
            raise ValueError(f"invalid tensor state entry: {name}")
        tensor = value.detach().cpu().contiguous()
        metadata = json.dumps(
            {"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        payload = tensor.view(torch.uint8).numpy().tobytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def tensor_state_metrics(state: dict[str, Tensor]) -> dict[str, float | str]:
    digest = tensor_state_sha256(state)
    squared = 0.0
    maximum = 0.0
    for value in state.values():
        tensor = value.detach().double().cpu()
        squared += float(tensor.square().sum())
        maximum = max(maximum, float(tensor.abs().max()))
    return {"l2": squared**0.5, "max_abs": maximum, "sha256": digest}


def tensor_state_delta_metrics(
    before: dict[str, Tensor], after: dict[str, Tensor]
) -> dict[str, float]:
    if set(before) != set(after):
        raise ValueError("parameter state keys changed across optimizer update")
    squared = 0.0
    maximum = 0.0
    for name in sorted(before):
        left = before[name].detach().double().cpu()
        right = after[name].detach().double().cpu()
        if left.shape != right.shape:
            raise ValueError(f"parameter shape changed across optimizer update: {name}")
        delta = right - left
        if not torch.isfinite(delta).all():
            raise ValueError(f"non-finite parameter update: {name}")
        squared += float(delta.square().sum())
        maximum = max(maximum, float(delta.abs().max()))
    return {"l2": squared**0.5, "max_abs": maximum}


def ema_formula_max_abs_error(
    before_ema: dict[str, Tensor],
    current: dict[str, Tensor],
    ema: dict[str, Tensor],
    decay: float,
) -> float:
    if set(before_ema) != set(current) or set(current) != set(ema):
        raise ValueError("current-policy EMA state keys differ")
    maximum = 0.0
    for name in sorted(current):
        before = before_ema[name].detach().cpu()
        value = current[name].detach().cpu()
        actual = ema[name].detach().cpu()
        if before.shape != value.shape or value.shape != actual.shape:
            raise ValueError(f"current-policy EMA shape differs: {name}")
        expected = before * decay + value * (1.0 - decay)
        error = float((actual - expected).abs().max())
        maximum = max(maximum, error)
        if not torch.allclose(actual, expected, atol=1.0e-7, rtol=1.0e-6):
            raise RuntimeError(f"current-policy EMA formula mismatch: {name}")
    return maximum


def build_update_telemetry(
    *,
    update: int,
    before: dict[str, Tensor],
    after: dict[str, Tensor],
    before_ema: dict[str, Tensor],
    ema: dict[str, Tensor],
    gradient_norm: float,
    old_policy_decay: float,
    current_policy_ema_decay: float,
    optimizer_stepped: bool,
    directional_groups: int,
    timestep_evaluations: int,
) -> dict[str, Any]:
    """Build and validate the fail-closed optimizer audit record."""

    if update <= 0 or not 0 <= old_policy_decay <= 1 or not 0 <= current_policy_ema_decay <= 1:
        raise ValueError("invalid optimizer telemetry update or decay")
    if not math.isfinite(gradient_norm) or gradient_norm < 0:
        raise RuntimeError("optimizer gradient norm is non-finite or negative")
    if directional_groups < 0 or timestep_evaluations < 0:
        raise ValueError("optimizer telemetry counters cannot be negative")
    before_metrics = tensor_state_metrics(before)
    current_metrics = tensor_state_metrics(after)
    ema_metrics = tensor_state_metrics(ema)
    delta_metrics = tensor_state_delta_metrics(before, after)
    ema_update_metrics = tensor_state_delta_metrics(before_ema, ema)
    current_vs_ema = tensor_state_delta_metrics(after, ema)
    ema_formula_error = ema_formula_max_abs_error(
        before_ema,
        after,
        ema,
        current_policy_ema_decay if optimizer_stepped else 1.0,
    )
    changed = before_metrics["sha256"] != current_metrics["sha256"]
    if optimizer_stepped:
        if gradient_norm <= 0:
            raise RuntimeError("optimizer step has a zero gradient norm")
        if not changed or delta_metrics["l2"] <= 0 or delta_metrics["max_abs"] <= 0:
            raise RuntimeError("optimizer step did not change the current RL delta")
        if ema_update_metrics["l2"] <= 0 or ema_update_metrics["max_abs"] <= 0:
            raise RuntimeError("optimizer step did not change the current-policy EMA")
    elif changed or delta_metrics["l2"] != 0 or delta_metrics["max_abs"] != 0:
        raise RuntimeError("current RL delta changed without an optimizer step")
    elif ema_update_metrics["l2"] != 0 or ema_update_metrics["max_abs"] != 0:
        raise RuntimeError("current-policy EMA changed without an optimizer step")
    return {
        "update": update,
        "optimizer_stepped": optimizer_stepped,
        "directional_groups": directional_groups,
        "timestep_evaluations": timestep_evaluations,
        "gradient_norm": gradient_norm,
        "old_policy_decay": old_policy_decay,
        "current_policy_ema_decay": current_policy_ema_decay,
        "pre_current_sha256": before_metrics["sha256"],
        "current_parameter_sha256": current_metrics["sha256"],
        "current_parameter_l2": current_metrics["l2"],
        "current_parameter_max_abs": current_metrics["max_abs"],
        "ema_parameter_sha256": ema_metrics["sha256"],
        "ema_parameter_l2": ema_metrics["l2"],
        "ema_parameter_max_abs": ema_metrics["max_abs"],
        "current_vs_ema_l2": current_vs_ema["l2"],
        "current_vs_ema_max_abs": current_vs_ema["max_abs"],
        "ema_update_l2": ema_update_metrics["l2"],
        "ema_update_max_abs": ema_update_metrics["max_abs"],
        "ema_formula_max_abs_error": ema_formula_error,
        "parameter_update_l2": delta_metrics["l2"],
        "parameter_update_max_abs": delta_metrics["max_abs"],
    }


def restore_policy_delta_states(adapter: Any, state: dict[str, Any]) -> None:
    """Restore all independent policy snapshots required for strict resume."""

    for key in ("current_delta", "old_delta", "ema_delta"):
        if not isinstance(state.get(key), dict):
            raise TypeError(f"RL checkpoint lacks tensor mapping: {key}")
    adapter.load_current_state(state["current_delta"])
    adapter.load_old_state(state["old_delta"])
    adapter.load_ema_state(state["ema_delta"])


def capture_policy_delta_states(adapter: Any) -> dict[str, dict[str, Tensor]]:
    current = adapter.current_state()
    old = {name: value.detach().cpu().clone() for name, value in adapter.old_state.items()}
    ema = adapter.ema_state_dict()
    if not current or set(current) != set(old) or set(old) != set(ema):
        raise RuntimeError("current/old/EMA policy checkpoint keys differ")
    return {"current_delta": current, "old_delta": old, "ema_delta": ema}


@dataclass(frozen=True)
class ConditionPoolContract:
    condition_pool_size: int
    selected_ids_sha256: str
    effective_dataset_sha256: str
    effective_config_sha256: str

    def metadata(self) -> dict[str, Any]:
        return {
            "condition_pool_size": self.condition_pool_size,
            "selected_ids_sha256": self.selected_ids_sha256,
            "effective_dataset_sha256": self.effective_dataset_sha256,
            "config_sha256": self.effective_config_sha256,
        }


def build_condition_pool_contract(
    rows: list[dict[str, Any]], *, base_config_sha256: str
) -> ConditionPoolContract:
    """Bind ordered condition membership and content into the runtime config."""

    ids = tuple(_condition_id(row, index) for index, row in enumerate(rows))
    if len(set(ids)) != len(ids):
        raise ValueError("RL condition pool contains duplicate condition IDs")
    selected_ids_sha256 = _canonical_sha256(ids)
    effective_dataset_sha256 = _canonical_sha256(
        [
            {"condition_id": condition_id, "row": row}
            for condition_id, row in zip(ids, rows, strict=True)
        ]
    )
    binding = {
        "base_config_sha256": base_config_sha256,
        "condition_pool_size": len(rows),
        "selected_ids_sha256": selected_ids_sha256,
        "effective_dataset_sha256": effective_dataset_sha256,
    }
    return ConditionPoolContract(
        condition_pool_size=len(rows),
        selected_ids_sha256=selected_ids_sha256,
        effective_dataset_sha256=effective_dataset_sha256,
        effective_config_sha256=_canonical_sha256(binding),
    )


def peft_lora_init_weights(value: str) -> bool | str:
    """Translate protocol 'default' into PEFT's boolean default initializer."""
    return True if value in {"teacher_default", "default"} else value


class TeacherBackboneAdapter:
    """Teacher-backed adapter with exact specialist + swappable RL-delta states."""

    def __init__(self, config: RLConfig, accelerator):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from peft import LoraConfig

        teacher_config = load_teacher_config(config.teacher_config)
        if (teacher_config.route, teacher_config.backbone) != (config.route, config.backbone):
            raise ValueError("RL and teacher route/backbone must match")
        self.config = config
        self.teacher_config = teacher_config
        self.accelerator = accelerator
        public_fp16 = config.policy_precision == "official_fp16"
        self.generator = TeacherGenerator(
            teacher_config,
            config.reference_checkpoint,
            allow_cross_route_checkpoint=bool(
                config.raw.get("allow_cross_route_checkpoint", False)
            ),
            expected_checkpoint_route=(
                str(config.raw.get("expected_checkpoint_route"))
                if config.raw.get("expected_checkpoint_route")
                else None
            ),
            weight_dtype=torch.float32 if public_fp16 else None,
            public_sd35_sampling=public_fp16,
        )
        # RL sampler settings are preregistered independently from the SFT card;
        # ensure rollout generation actually consumes them rather than silently
        # falling back to the teacher's inference defaults.
        self.generator.config = replace(
            teacher_config,
            inference_steps=config.sampler_steps,
            inference_guidance_scale=config.guidance_scale,
        )
        self.generator.prepare()
        if public_fp16:
            # The released SD3.5 OPSD trainer keeps the denoiser/LoRA weights in
            # FP32, runs its text encoders in FP16, and executes denoiser forwards
            # under FP16 autocast.  Loading the whole teacher pipeline directly as
            # BF16 is not the public policy-compute recipe even when the loss math
            # and sampler are otherwise identical.
            for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
                encoder = getattr(self.generator.pipe, name, None)
                if encoder is not None:
                    encoder.to(dtype=torch.float16)
            self.generator.weight_dtype = torch.float16
        transformer = self.generator.transformer
        base = transformer.base if isinstance(transformer, SD35EditTransformer) else transformer
        base.requires_grad_(False)
        source_lora = getattr(base, "peft_config", {}).get("default")
        if source_lora is None:
            raise RuntimeError("RL initialization checkpoint did not load a default LoRA adapter")
        self.source_lora_rank = int(source_lora.r)
        self.source_lora_alpha = int(source_lora.lora_alpha)
        policy_lora_rank = config.policy_lora_rank or teacher_config.lora_rank
        policy_lora_alpha = config.policy_lora_alpha or teacher_config.lora_alpha
        policy_lora_init = peft_lora_init_weights(config.policy_lora_init)
        delta = LoraConfig(
            r=policy_lora_rank,
            lora_alpha=policy_lora_alpha,
            lora_dropout=0.0,
            init_lora_weights=policy_lora_init,
            target_modules=list(teacher_config.lora_target_modules),
        )
        try:
            base.add_adapter(delta, adapter_name="rl_delta")
        except TypeError:
            base.add_adapter("rl_delta", delta)
        self._activate_delta(base, True)
        self.delta_names = tuple(
            name for name, parameter in transformer.named_parameters() if "rl_delta" in name
        )
        if not self.delta_names:
            raise RuntimeError("RL-delta LoRA created no parameters")
        self.policy_lora_rank = policy_lora_rank
        self.policy_lora_alpha = policy_lora_alpha
        self.policy_lora_init = config.policy_lora_init
        self.policy_precision = config.policy_precision
        self.policy_tf32_allowed = public_fp16
        for name, parameter in transformer.named_parameters():
            parameter.requires_grad_(name in self.delta_names)
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        self.policy_parameter_dtypes = tuple(
            sorted(
                {
                    str(value.dtype)
                    for value in transformer.parameters()
                    if value.is_floating_point()
                }
            )
        )
        if public_fp16 and self.policy_parameter_dtypes != ("torch.float32",):
            raise RuntimeError("official FP16 policy requires FP32 denoiser parameters")
        self.old_state = {
            name: parameter.detach().clone()
            for name, parameter in transformer.named_parameters()
            if name in self.delta_names
        }
        self.ema_state = {name: value.detach().clone() for name, value in self.old_state.items()}
        self.transformer = accelerator.prepare(transformer)
        self.generator.transformer = self.transformer
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            teacher_config.pretrained_model, subfolder="scheduler"
        )
        self.training_timesteps, self.training_sigmas = frozen_training_schedule(self.scheduler)

    def _raw(self):
        return self.accelerator.unwrap_model(self.transformer)

    @contextlib.contextmanager
    def policy_compute_context(self):
        """Scope public policy TF32 flags away from the exact VAE decoder."""

        if not getattr(self, "policy_tf32_allowed", False):
            yield
            return
        previous_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
        previous_cudnn = bool(torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul
            torch.backends.cudnn.allow_tf32 = previous_cudnn

    @staticmethod
    def _base(transformer):
        return transformer.base if isinstance(transformer, SD35EditTransformer) else transformer

    @staticmethod
    def _activate_delta(base, enabled: bool) -> None:
        adapters = ["default", "rl_delta"] if enabled else ["default"]
        if hasattr(base, "set_adapters"):
            base.set_adapters(adapters)
        elif len(adapters) == 1 and hasattr(base, "set_adapter"):
            base.set_adapter(adapters[0])
        else:
            raise RuntimeError("Pinned PEFT/diffusers cannot compose specialist and RL adapters")

    def current_parameters(self) -> list[Tensor]:
        named = dict(self._raw().named_parameters())
        return [named[name] for name in self.delta_names]

    def current_state(self) -> dict[str, Tensor]:
        named = dict(self._raw().named_parameters())
        return {name: named[name].detach().cpu().clone() for name in self.delta_names}

    def _current_live_state(self) -> dict[str, Tensor]:
        named = dict(self._raw().named_parameters())
        return {name: named[name].detach().clone() for name in self.delta_names}

    def load_current_state(self, value: dict[str, Tensor]) -> None:
        named = dict(self._raw().named_parameters())
        if set(value) != set(self.delta_names):
            raise ValueError("RL-delta checkpoint parameter names differ")
        for name in self.delta_names:
            named[name].data.copy_(value[name].to(named[name]))

    def load_old_state(self, value: dict[str, Tensor]) -> None:
        named = dict(self._raw().named_parameters())
        if set(value) != set(self.delta_names):
            raise ValueError("old RL-delta checkpoint parameter names differ")
        self.old_state = {
            name: value[name].detach().to(named[name]).clone() for name in self.delta_names
        }

    def ema_state_dict(self) -> dict[str, Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.ema_state.items()}

    def load_ema_state(self, value: dict[str, Tensor]) -> None:
        named = dict(self._raw().named_parameters())
        if set(value) != set(self.delta_names):
            raise ValueError("EMA RL-delta checkpoint parameter names differ")
        self.ema_state = {
            name: value[name].detach().to(named[name]).clone() for name in self.delta_names
        }

    @torch.no_grad()
    def update_ema(self, decay: float) -> None:
        soft_update_(
            list(self.ema_state.values()),
            [value.detach() for value in self.current_parameters()],
            decay,
        )

    @contextlib.contextmanager
    def model_state(self, state: str) -> Iterator[None]:
        raw = self._raw()
        base = self._base(raw)
        current = None
        if state == "reference":
            self._activate_delta(base, False)
        elif state in {"old", "ema"}:
            # Keep swap buffers on the policy GPU.  Copying the full RL delta
            # GPU→CPU→GPU twice per condition would starve the six rollouts.
            current = self._current_live_state()
            swap = self.old_state if state == "old" else self.ema_state
            self.load_current_state(swap)
            self._activate_delta(base, True)
        elif state == "current":
            self._activate_delta(base, True)
        else:
            raise ValueError(f"unknown model state {state}")
        try:
            yield
        finally:
            if current is not None:
                self.load_current_state(current)
            self._activate_delta(base, True)

    @torch.no_grad()
    def sample_clean(self, row: dict[str, Any], seed: int, *, state: str = "old") -> Tensor:
        # DiffusionNFT collects data with the frozen behavior/old policy, then
        # updates current against that snapshot.  Sampling current here would
        # make the behavior target move before its EMA synchronization.
        if state not in {"current", "old", "ema"}:
            raise ValueError("clean sampling state must be current, old, or ema")
        with self.model_state(state), self.policy_compute_context():
            return self.generator.sample_clean_latents(
                row, seed=seed, solver=getattr(self.config, "sampler_solver", "flow")
            ).detach()

    def decode(self, latent: Tensor):
        with torch.no_grad():
            return self.generator._decode(latent)

    def _pack(self, row: dict[str, Any], clean: Tensor, noisy: Tensor):
        batch = prepare_generation_sample(
            row, self.teacher_config.inference_resolution, self.teacher_config.max_references
        )
        encoded = encode_edit_condition(
            self.generator.vae,
            batch,
            device=self.accelerator.device,
            dtype=self.generator.weight_dtype,
            target_sample=False,
        )
        encoded = replace(encoded, target_latent=clean)
        packed = pack_edit_condition(
            batch,
            encoded,
            noisy,
            patch_size=(
                int(self.generator.pipe.transformer.config.patch_size)
                if self.config.backbone == "sd35"
                else 2
            ),
            sequence_multiple=32 if self.config.backbone == "zimage" else 1,
        )
        if batch.reference_roles:
            if self.config.backbone == "sd35":
                specs = (
                    (self.generator.pipe.tokenizer, 75),
                    (self.generator.pipe.tokenizer_2, 75),
                    (
                        self.generator.pipe.tokenizer_3,
                        self.teacher_config.max_sequence_length - 1,
                    ),
                )
            else:
                specs = (
                    (
                        self.generator.pipe.tokenizer,
                        self.teacher_config.max_sequence_length - 32,
                    ),
                )
            prompt = budget_edit_prompt(batch.instruction, batch.reference_roles, specs)
            packed = replace(packed, prompt=prompt.text, prompt_variants=prompt.encoder_texts)
        return packed

    def predict_velocity(
        self,
        state: str,
        row: dict[str, Any],
        clean: Tensor,
        noisy: Tensor,
        timesteps: Tensor,
        *,
        prepared: dict[str, Any] | None = None,
    ) -> Tensor:
        packed = (
            replace(prepared["packed"], noisy_target=noisy)
            if prepared is not None
            else self._pack(row, clean, noisy)
        )
        grad = state == "current"
        context = contextlib.nullcontext() if grad else torch.no_grad()
        with self.model_state(state), context, self.policy_compute_context():
            if self.config.backbone == "sd35":
                prompts = packed.prompt_variants or (packed.prompt,) * 3
                if prepared is not None:
                    embeds, pooled = prepared["prompt_embeddings"]
                else:
                    with torch.no_grad():
                        embeds, _, pooled, _ = self.generator.pipe.encode_prompt(
                            prompt=[prompts[0]],
                            prompt_2=[prompts[1]],
                            prompt_3=[prompts[2]],
                            device=self.accelerator.device,
                            num_images_per_prompt=1,
                            do_classifier_free_guidance=False,
                            max_sequence_length=self.teacher_config.max_sequence_length,
                        )
                kwargs = {
                    "hidden_states": packed.noisy_target,
                    "timestep": timesteps,
                    "encoder_hidden_states": embeds.to(self.generator.weight_dtype),
                    "pooled_projections": pooled.to(self.generator.weight_dtype),
                    "return_dict": False,
                }
                if packed.condition_latents:
                    kwargs["condition_latents"] = packed.condition_latents
                return self.transformer(**kwargs)[0]
            normalized = (1000 - timesteps) / 1000
            if packed.condition_latents:
                if prepared is not None:
                    embeds = prepared["prompt_embeddings"]
                else:
                    with torch.no_grad():
                        embeds = encode_zimage_omni_prompt(
                            self.generator.pipe,
                            packed.prompt,
                            num_condition_images=len(packed.condition_latents),
                            device=self.accelerator.device,
                            max_sequence_length=self.teacher_config.max_sequence_length,
                        )
                segments = [latent.squeeze(0).unsqueeze(1) for latent in packed.condition_latents]
                segments.append(packed.noisy_target.squeeze(0).unsqueeze(1))
                output = self.transformer(
                    x=[segments],
                    t=normalized,
                    cap_feats=embeds,
                    siglip_feats=[None],
                    image_noise_mask=[list(packed.image_noise_mask)],
                    return_dict=False,
                )[0]
            else:
                if prepared is not None:
                    embeds = prepared["prompt_embeddings"]
                else:
                    with torch.no_grad():
                        embeds, _ = self.generator.pipe.encode_prompt(
                            prompt=[packed.prompt],
                            max_sequence_length=self.teacher_config.max_sequence_length,
                        )
                output = self.transformer(
                    list(packed.noisy_target.unsqueeze(2).unbind(0)),
                    normalized,
                    embeds,
                    return_dict=False,
                )[0]
            return -torch.stack(output).squeeze(2)

    def prepare_velocity_context(self, row: dict[str, Any], clean: Tensor) -> dict[str, Any]:
        """Cache state-independent VAE/text features across NFT timesteps and policies."""

        packed = self._pack(row, clean, clean)
        with torch.no_grad():
            if self.config.backbone == "sd35":
                prompts = packed.prompt_variants or (packed.prompt,) * 3
                embeds, _, pooled, _ = self.generator.pipe.encode_prompt(
                    prompt=[prompts[0]],
                    prompt_2=[prompts[1]],
                    prompt_3=[prompts[2]],
                    device=self.accelerator.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                    max_sequence_length=self.teacher_config.max_sequence_length,
                )
                prompt_embeddings: Any = (embeds, pooled)
            elif packed.condition_latents:
                prompt_embeddings = encode_zimage_omni_prompt(
                    self.generator.pipe,
                    packed.prompt,
                    num_condition_images=len(packed.condition_latents),
                    device=self.accelerator.device,
                    max_sequence_length=self.teacher_config.max_sequence_length,
                )
            else:
                prompt_embeddings, _ = self.generator.pipe.encode_prompt(
                    prompt=[packed.prompt],
                    max_sequence_length=self.teacher_config.max_sequence_length,
                )
        return {"packed": packed, "prompt_embeddings": prompt_embeddings}


class DiffusionNFTRunner:
    def __init__(self, config: RLConfig, *, max_conditions: int | None = None):
        from accelerate import Accelerator
        from accelerate.utils import set_seed

        self.config = config
        self.accelerator = Accelerator(
            mixed_precision="fp16" if config.policy_precision == "official_fp16" else "bf16"
        )
        if self.accelerator.num_processes != config.world_size:
            raise RuntimeError(
                f"RL requires exactly 6 policy ranks, got {self.accelerator.num_processes}"
            )
        set_seed(config.seed, device_specific=False)
        requested_conditions = (
            config.condition_pool_size if max_conditions is None else int(max_conditions)
        )
        if not 0 < requested_conditions <= config.condition_pool_size:
            raise ValueError(
                "max_conditions must be positive and cannot exceed condition_pool_size"
            )
        self.rows = self._load_rows(requested_conditions)
        if len(self.rows) != requested_conditions:
            raise ValueError(
                f"RL condition pool requested {requested_conditions} rows, got {len(self.rows)}"
            )
        self.pool_contract = build_condition_pool_contract(
            self.rows, base_config_sha256=config.sha256
        )
        ids = tuple(_condition_id(row, index) for index, row in enumerate(self.rows))
        self.rows_by_id = dict(zip(ids, self.rows, strict=True))
        self.sampler = self._make_sampler(ids)
        self.adapter = self._make_adapter()
        parameters = self.adapter.current_parameters()
        self.optimizer = self.accelerator.prepare(
            torch.optim.AdamW(
                parameters,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
        )
        refl_schedule = (config.raw.get("refl") or {}).get("learning_rate_schedule")
        if refl_schedule:
            boundary = int(refl_schedule["boundary_update"])
            first = float(refl_schedule["first_multiplier"])
            second = float(refl_schedule["second_multiplier"])

            def lr_multiplier(step):
                return first if step < boundary else second
        else:

            def lr_multiplier(_step):
                return 1.0
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_multiplier
        )
        self.running = RunningMoments()
        self.update = 0
        self.reward_watermark = 0
        self.zero_std_groups = 0
        self.groups_processed = 0
        self.optimizer_updates = 0
        self.reward_count = 0
        self.reward_sum = 0.0
        self.reward_sum_squares = 0.0
        self.positive_branches = 0
        self.negative_branches = 0
        self.neutral_branches = 0
        self.gradient_norm_count = 0
        self.gradient_norm_sum = 0.0
        self.gradient_norm_max = 0.0
        self.update_telemetry_count = 0
        self.last_update_telemetry: dict[str, Any] | None = None
        self.code_sha256 = code_bundle_sha256(Path(__file__).resolve().parents[2])
        if len(self.rows) < config.conditions_per_update:
            raise ValueError(
                f"RL requires at least {config.conditions_per_update} train conditions, "
                f"got {len(self.rows)}"
            )
        run = config.output_dir
        self.client = self._make_reward_client()
        run.mkdir(parents=True, exist_ok=True)

    def _make_adapter(self):
        return TeacherBackboneAdapter(self.config, self.accelerator)

    def _make_sampler(self, ids: tuple[str, ...]) -> GroupSampler:
        return GroupSampler(
            ids,
            self.config.route,
            candidates_per_condition=self.config.candidates_per_condition,
            seed=self.config.seed,
        )

    def _make_reward_client(self):
        return RewardClient(
            self.config.reward_endpoint,
            self.config.output_dir / "reward-cache.sqlite",
            self.config.output_dir / "reward-raw.jsonl",
        )

    def _candidate_for_reward(self, clean: Tensor):
        return self.adapter.decode(clean)

    def _skip_zero_std(self) -> bool:
        return True

    def _load_rows(self, maximum: int | None) -> list[dict[str, Any]]:
        teacher = load_teacher_config(self.config.teacher_config)
        if maximum is None:
            raise ValueError("condition pool size must be explicit")
        if self.config.condition_pool_adapter == T2I_CONDITION_POOL_ADAPTER:
            from src.rl.t2i_condition_pool import load_t2i_condition_pool

            dataset, rows = load_t2i_condition_pool(
                teacher.dataset_dir, teacher.route, limit=maximum
            )
            if dataset.release.release_json_sha256 != self.config.dataset_manifest_sha256:
                raise ValueError("T2I RL config differs from the frozen train release")
            return rows
        from src.teacher.data import load_training_dataset

        dataset = load_training_dataset(
            teacher.dataset_sources,
            teacher.route,
            teacher.external_edit_sources,
            teacher.external_multi_sources,
            teacher.external_parquet_multi_sources,
            teacher.external_parquet_edit_sources,
        )
        return list(itertools.islice(dataset.records(epoch=0, start_offset=0), maximum))

    def _reward_condition_images(self, row: dict[str, Any]) -> list[dict[str, str]]:
        batch = prepare_generation_sample(
            row,
            self.config.resolution,
            self.adapter.teacher_config.max_references,
        )
        values = []
        for index, image in enumerate(batch.condition_images):
            data_url, digest = _tensor_data_url(image)
            role = "source" if row["input_mode"] == "i2i" else f"reference_{index}"
            values.append({"role": role, "sha256": digest, "data_url": data_url})
        return values

    def _score_group(self, row: dict[str, Any], local_candidate) -> Tensor:
        gathered: list[Any] = [None] * self.accelerator.num_processes
        torch.distributed.all_gather_object(gathered, _pil_data_url(local_candidate))
        result: dict[str, Any] | None = None
        if self.accelerator.is_main_process:
            try:
                request = build_reward_group_request(
                    route=self.config.route,
                    rubric_version=self.config.reward_prompt_sha256,
                    instruction=row["prompt"],
                    condition_images=self._reward_condition_images(row),
                    candidates=gathered,
                )
                response = self.client.score_group(request)
                rewards = [float(candidate["reward"]) for candidate in response["candidates"]]
                if len(rewards) != self.config.candidates_per_condition:
                    raise RuntimeError("reward group did not return one score per policy rank")
                result = {"ok": True, "rewards": rewards}
            # Rank 0 must broadcast every failure class; otherwise the other
            # five ranks block forever in broadcast_object_list.
            except Exception as error:  # noqa: BLE001
                failure = {
                    "update": self.update,
                    "condition_id": _condition_id(row, self.update),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                with (self.config.output_dir / "reward-incomplete.jsonl").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(failure, sort_keys=True) + "\n")
                result = {
                    "ok": False,
                    "error": (
                        f"reward group incomplete at update {self.update}: "
                        f"{type(error).__name__}: {error}"
                    ),
                }
        values = [result]
        torch.distributed.broadcast_object_list(values, src=0)
        result = values[0]
        if not isinstance(result, dict) or not result.get("ok"):
            message = (
                result.get("error", "reward group failed without diagnostics")
                if isinstance(result, dict)
                else "reward group returned no result"
            )
            raise RuntimeError(message)
        self.reward_watermark += len(result["rewards"])
        return torch.tensor(result["rewards"], device=self.accelerator.device, dtype=torch.float32)

    def _metadata(self) -> dict[str, Any]:
        return {
            "format": "rethinkopd-diffusionnft-v1",
            "base_config_sha256": self.config.sha256,
            **self.pool_contract.metadata(),
            "dataset_manifest_sha256": self.config.dataset_manifest_sha256,
            "condition_pool_adapter": self.config.condition_pool_adapter,
            "reference_checkpoint_sha256": checkpoint_bundle_sha256(
                self.config.reference_checkpoint
            ),
            "code_sha256": self.code_sha256,
            "route": self.config.route,
            "backbone": self.config.backbone,
            "world_size": self.config.world_size,
            "candidates_per_condition": self.config.candidates_per_condition,
            "conditions_per_update": self.config.conditions_per_update,
            "train_timesteps_per_sample": self.config.train_timesteps_per_sample,
            "old_policy_decay_schedule": self.config.old_policy_decay_schedule,
            "current_policy_ema_schedule": self.config.current_policy_ema_schedule,
            "learning_rate": self.config.learning_rate,
            "weight_decay": self.config.weight_decay,
            "sampler_steps": self.config.sampler_steps,
            "sampler_solver": self.config.sampler_solver,
            "guidance_scale": self.config.guidance_scale,
            "policy_lora": {
                "rank": self.config.policy_lora_rank or self.adapter.teacher_config.lora_rank,
                "alpha": self.config.policy_lora_alpha
                or self.adapter.teacher_config.lora_alpha,
                "init": self.config.policy_lora_init,
            },
            "policy_precision": {
                "contract": self.config.policy_precision,
                "accelerator_mixed_precision": (
                    "fp16" if self.config.policy_precision == "official_fp16" else "bf16"
                ),
                "input_dtype": str(self.adapter.generator.weight_dtype),
                "rollout_latent_dtype": str(
                    self.adapter.generator.weight_dtype
                    if getattr(self.adapter.generator, "public_sd35_sampling", False)
                    else torch.float32
                ),
                "guidance_packing": (
                    "conditional_only_at_guidance_le_1"
                    if getattr(self.adapter.generator, "public_sd35_sampling", False)
                    else "native_conditioned_two_item"
                ),
                "timestep_construction": (
                    "floor_sigma_times_1000_long"
                    if getattr(self.adapter.generator, "public_sd35_sampling", False)
                    else "scheduler_native"
                ),
                "parameter_dtypes": list(self.adapter.policy_parameter_dtypes),
                "tf32_allowed": self.adapter.policy_tf32_allowed,
                "tf32_scope": (
                    "denoiser_forward_only"
                    if self.adapter.policy_tf32_allowed
                    else "process_default"
                ),
                "runtime_default_tf32_matmul_allowed": bool(
                    torch.backends.cuda.matmul.allow_tf32
                ),
                "runtime_default_tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
            },
        }

    def state_dict(self, *, rank_rng_states: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            **capture_policy_delta_states(self.adapter),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "scaler": self.accelerator.scaler.state_dict() if self.accelerator.scaler else None,
            "update": self.update,
            "outer_iteration": self.update,
            "sampler": self.sampler.state_dict(),
            "rank_rng_states": rank_rng_states or [capture_rng_state()],
            "running_moments": self.running.state_dict(),
            "reward_watermark": self.reward_watermark,
            "zero_std_groups": self.zero_std_groups,
            "groups_processed": self.groups_processed,
            "optimizer_updates": self.optimizer_updates,
            "reward_count": self.reward_count,
            "reward_sum": self.reward_sum,
            "reward_sum_squares": self.reward_sum_squares,
            "positive_branches": self.positive_branches,
            "negative_branches": self.negative_branches,
            "neutral_branches": self.neutral_branches,
            "gradient_norm_count": self.gradient_norm_count,
            "gradient_norm_sum": self.gradient_norm_sum,
            "gradient_norm_max": self.gradient_norm_max,
            "update_telemetry_count": self.update_telemetry_count,
            "last_update_telemetry": self.last_update_telemetry,
        }

    def save(self, name: str) -> Path:
        self.accelerator.wait_for_everyone()
        path = self.config.output_dir / f"{name}.pt"
        rank_rng_states: list[dict[str, Any] | None] = [
            None for _ in range(self.accelerator.num_processes)
        ]
        torch.distributed.all_gather_object(rank_rng_states, capture_rng_state())
        if any(value is None for value in rank_rng_states):
            raise RuntimeError("failed to gather one RNG state per policy rank")
        if self.accelerator.is_main_process:
            save_checkpoint_atomic(
                path,
                self.state_dict(rank_rng_states=[value for value in rank_rng_states if value]),
                metadata=self._metadata(),
            )
        self.accelerator.wait_for_everyone()
        return path

    def export_teacher_bundle(self, checkpoint: str | Path, output: str | Path) -> Path:
        """Export checkpoint EMA specialist+RL policy for full13 evaluation."""

        from src.rl.export import export_post_rl_teacher_bundle

        self.accelerator.wait_for_everyone()
        destination = Path(output)
        if self.accelerator.is_main_process:
            export_post_rl_teacher_bundle(
                adapter=self.adapter,
                rl_config=self.config,
                rl_checkpoint=Path(checkpoint),
                output=destination,
            )
        self.accelerator.wait_for_everyone()
        return destination

    def resume(
        self,
        path: str | Path,
        *,
        transport_migration_from_code_sha256: str | None = None,
        lineage_metadata_overrides: dict[str, str] | None = None,
    ) -> None:
        expected = self._metadata()
        if lineage_metadata_overrides is not None:
            allowed = {"base_config_sha256", "config_sha256", "code_sha256"}
            if set(lineage_metadata_overrides) != allowed:
                raise ValueError("lineage resume requires exactly three approved hash overrides")
            expected.update(lineage_metadata_overrides)
        if transport_migration_from_code_sha256 is not None:
            if lineage_metadata_overrides is not None:
                raise ValueError("lineage and transport migrations cannot be combined")
            expected["code_sha256"] = transport_migration_from_code_sha256
        state = load_checkpoint(path, expected)
        restore_policy_delta_states(self.adapter, state)
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        if self.accelerator.scaler and state.get("scaler"):
            self.accelerator.scaler.load_state_dict(state["scaler"])
        self.update = int(state["update"])
        self.sampler.load_state_dict(state["sampler"])
        rank_rng_states = state.get("rank_rng_states")
        if not isinstance(rank_rng_states, list) or len(rank_rng_states) != self.config.world_size:
            raise ValueError("RL checkpoint lacks one RNG state per policy rank")
        restore_rng_state(rank_rng_states[self.accelerator.process_index])
        self.running.load_state_dict(state["running_moments"])
        self.reward_watermark = int(state["reward_watermark"])
        self.zero_std_groups = int(state["zero_std_groups"])
        self.groups_processed = int(state["groups_processed"])
        self.optimizer_updates = int(state["optimizer_updates"])
        self.reward_count = int(state["reward_count"])
        self.reward_sum = float(state["reward_sum"])
        self.reward_sum_squares = float(state["reward_sum_squares"])
        self.positive_branches = int(state["positive_branches"])
        self.negative_branches = int(state["negative_branches"])
        self.neutral_branches = int(state["neutral_branches"])
        self.gradient_norm_count = int(state["gradient_norm_count"])
        self.gradient_norm_sum = float(state["gradient_norm_sum"])
        self.gradient_norm_max = float(state["gradient_norm_max"])
        self.update_telemetry_count = int(state["update_telemetry_count"])
        self.last_update_telemetry = state["last_update_telemetry"]
        if self.update_telemetry_count != self.update:
            raise ValueError("RL checkpoint telemetry count does not match update")
        if self.update > 0 and (
            not isinstance(self.last_update_telemetry, dict)
            or int(self.last_update_telemetry.get("update", -1)) != self.update
        ):
            raise ValueError("RL checkpoint lacks telemetry for its final update")
        self._restore_extra_state(state)

    def _restore_extra_state(self, state: dict[str, Any]) -> None:
        """Optional algorithm-specific strict checkpoint state."""

    def _on_run_start(self) -> None:
        """Optional monitoring baseline, before the initial checkpoint is saved."""

    def _on_update_end(self) -> bool:
        """Return true only for a cooperative stop at a complete update boundary."""
        return False

    def _running_moments_for_group(self, row: dict[str, Any]) -> RunningMoments:
        """Choose the online reward scale used by a complete candidate group."""
        del row
        return self.running

    def _run_report_fields(self) -> dict[str, Any]:
        return {}

    def _probe_rows(self, count: int) -> list[tuple[str, dict[str, Any], int]]:
        available = len(self.rows_by_id)
        sampler_state = self.sampler.state_dict()
        remaining = available - int(sampler_state["cursor"])
        if count <= 0 or count > remaining:
            raise ValueError(
                f"probe visualization count must be in [1, unseen_conditions_in_epoch={remaining}]"
            )
        ids = tuple(self.rows_by_id)
        sampler = GroupSampler(ids, self.config.route)
        sampler.load_state_dict(sampler_state)
        selected = []
        for _ in range(count):
            group = sampler.next_group(outer_iteration=self.update)
            condition_id = str(group[0]["condition_id"])
            selected.append(
                (condition_id, self.rows_by_id[condition_id], group[0]["candidate_seed"])
            )
        return selected

    def _probe_selection_contract(
        self, selected: list[tuple[str, dict[str, Any], int]]
    ) -> dict[str, Any]:
        """Bind probes to the exact next, never-trained conditions in epoch zero."""

        state = self.sampler.state_dict()
        cursor = int(state["cursor"])
        if int(state["epoch"]) != 0:
            raise ValueError("formal unseen probe requires training to remain within epoch zero")
        expected_trained = self.update * self.config.conditions_per_update
        if cursor != expected_trained:
            raise ValueError(
                "formal unseen probe sampler cursor mismatch: "
                f"expected {expected_trained}, got {cursor}"
            )
        order = self.sampler._order()
        trained_ids = order[:cursor]
        probe_ids = [condition_id for condition_id, _, _ in selected]
        if probe_ids != order[cursor : cursor + len(probe_ids)]:
            raise ValueError("probe rows are not the exact next sampler conditions")
        overlap = set(trained_ids).intersection(probe_ids)
        if overlap or len(set(probe_ids)) != len(probe_ids):
            raise ValueError("unseen probe conditions overlap training or contain duplicates")
        return {
            "sampler_state_before_probe": state,
            "condition_pool_size": len(order),
            "trained_condition_count": len(trained_ids),
            "trained_condition_ids_sha256": _canonical_sha256(trained_ids),
            "probe_condition_count": len(probe_ids),
            "probe_condition_ids_sha256": _canonical_sha256(probe_ids),
            "train_probe_intersection_count": 0,
            "selection": "exact_next_conditions_without_sampler_advance",
        }

    def _render_probe_label(
        self,
        label: str,
        selected: list[tuple[str, dict[str, Any], int]],
    ) -> list[dict[str, Any]]:
        root = self.config.output_dir / "probe-visuals"
        images_root = root / label
        if self.accelerator.is_main_process:
            images_root.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()
        records = []
        for index, (condition_id, row, seed) in enumerate(selected):
            clean = self.adapter.sample_clean(
                row, int(seed), state=self._deployment_policy_state()
            )
            image = self.adapter.decode(clean)
            if self.accelerator.is_main_process:
                batch = prepare_generation_sample(
                    row,
                    self.config.resolution,
                    self.adapter.teacher_config.max_references,
                )
                condition_hashes = [
                    _tensor_data_url(tensor)[1] for tensor in batch.condition_images
                ]
                name = f"{index:02d}-{hashlib.sha256(condition_id.encode()).hexdigest()[:12]}.png"
                path = images_root / name
                image.save(path)
                records.append(
                    {
                        "label": label,
                        "condition_id": condition_id,
                        "route": self.config.route,
                        "prompt": str(row["prompt"]),
                        "prompt_sha256": hashlib.sha256(str(row["prompt"]).encode()).hexdigest(),
                        "seed": int(seed),
                        "condition_roles": list(batch.reference_roles),
                        "condition_image_sha256": condition_hashes,
                        "image_path": str(path),
                        "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
        self.accelerator.wait_for_everyone()
        return records

    def _render_probe_grid(
        self,
        selected: list[tuple[str, dict[str, Any], int]],
        pre: list[dict[str, Any]],
        post: list[dict[str, Any]],
    ) -> Path:
        from PIL import Image, ImageDraw, ImageFont, ImageOps

        root = self.config.output_dir / "probe-visuals"
        grid_path = root / "PROBE_GRID.png"
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        font = (
            ImageFont.truetype(str(font_path), 18)
            if font_path.is_file()
            else ImageFont.load_default()
        )
        small = (
            ImageFont.truetype(str(font_path), 14)
            if font_path.is_file()
            else ImageFont.load_default()
        )
        width = 1280
        header = 50
        row_height = 330
        canvas = Image.new("RGB", (width, header + row_height * len(selected)), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 15), "CONDITIONS", fill="black", font=font)
        draw.text((380, 15), "PRE-RL", fill="black", font=font)
        draw.text((680, 15), "POST-RL", fill="black", font=font)
        draw.text((980, 15), "PROMPT", fill="black", font=font)
        for index, ((condition_id, row, seed), before, after) in enumerate(
            zip(selected, pre, post, strict=True)
        ):
            top = header + index * row_height
            draw.line((0, top, width, top), fill="#cccccc", width=2)
            batch = prepare_generation_sample(
                row,
                self.config.resolution,
                self.adapter.teacher_config.max_references,
            )
            conditions = list(batch.condition_images)
            if conditions:
                columns = min(4, len(conditions))
                rows = math.ceil(len(conditions) / columns)
                tile_w = 340 // columns
                tile_h = 270 // rows
                for condition_index, tensor in enumerate(conditions):
                    condition = _tensor_pil(tensor)
                    thumb = ImageOps.contain(condition, (tile_w - 6, tile_h - 6))
                    x = 10 + (condition_index % columns) * tile_w
                    y = top + 10 + (condition_index // columns) * tile_h
                    canvas.paste(thumb, (x, y))
                    condition.close()
                    if thumb is not condition:
                        thumb.close()
            for x, record in ((370, before), (670, after)):
                with Image.open(record["image_path"]) as source:
                    thumb = ImageOps.contain(source.convert("RGB"), (280, 280))
                    canvas.paste(thumb, (x, top + 10))
                    thumb.close()
            prompt = "\n".join(textwrap.wrap(str(row["prompt"]), width=34)[:12])
            draw.multiline_text((970, top + 10), prompt, fill="black", font=small, spacing=3)
            draw.text(
                (970, top + 295),
                f"id={condition_id[:12]} seed={seed}",
                fill="#444444",
                font=small,
            )
        canvas.save(grid_path)
        canvas.close()
        return grid_path

    def render_pre_post_probe(
        self,
        pre_checkpoint: str | Path,
        post_checkpoint: str | Path,
        *,
        count: int = 4,
    ) -> Path:
        """Generate hash-bound same-condition pre/post samples for Gate E review."""

        selected = self._probe_rows(count)
        selection_contract = self._probe_selection_contract(selected)
        self.resume(pre_checkpoint)
        pre = self._render_probe_label("pre-rl", selected)
        self.resume(post_checkpoint)
        post = self._render_probe_label("post-rl", selected)
        grid_path = self.config.output_dir / "probe-visuals/PROBE_GRID.png"
        if self.accelerator.is_main_process:
            grid_path = self._render_probe_grid(selected, pre, post)
            payload = {
                "complete": True,
                "human_review_complete": False,
                "route": self.config.route,
                "backbone": self.config.backbone,
                "sampler": {
                    "steps": self.config.sampler_steps,
                    "guidance_scale": self.config.guidance_scale,
                },
                "policy_state": self._deployment_policy_state(),
                "config_sha256": self.config.sha256,
                "code_sha256": self.code_sha256,
                "selection_contract": selection_contract,
                "pre_checkpoint": str(pre_checkpoint),
                "post_checkpoint": str(post_checkpoint),
                "pre_checkpoint_sha256": file_sha256(Path(pre_checkpoint)),
                "post_checkpoint_sha256": file_sha256(Path(post_checkpoint)),
                "run_metadata": self._metadata(),
                "grid": str(grid_path),
                "samples": [
                    {"pre": before, "post": after} for before, after in zip(pre, post, strict=True)
                ],
            }
            (grid_path.parent / "PROBE_SAMPLES.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        self.accelerator.wait_for_everyone()
        # Leave every rank at persisted raw current after temporarily rendering checkpoint EMA.
        self.resume(post_checkpoint)
        return grid_path

    def _backward_directional_group(
        self,
        *,
        row: dict[str, Any],
        clean: Tensor,
        advantages: Tensor | None = None,
        optimality: Tensor,
        rank: int,
        candidate_seed: int,
        initialization_checked: bool,
        reward_index: int | None = None,
        group_index: int | None = None,
        global_reward_std: float | None = None,
    ) -> tuple[list[float], bool]:
        del advantages, group_index, global_reward_std
        return self._backward_nft_directional_group(
            row=row,
            clean=clean,
            optimality=optimality,
            rank=rank,
            reward_index=rank if reward_index is None else reward_index,
            candidate_seed=candidate_seed,
            initialization_checked=initialization_checked,
            timestep_count=self.config.train_timesteps_per_sample,
        )

    def _backward_nft_directional_group(
        self,
        *,
        row: dict[str, Any],
        clean: Tensor,
        optimality: Tensor,
        rank: int,
        candidate_seed: int,
        initialization_checked: bool,
        timestep_count: int,
        reward_index: int | None = None,
        loss_multiplier: float = 1.0,
        beta: float | None = None,
        kl_weight: float | None = None,
        **_unused: Any,
    ) -> tuple[list[float], bool]:
        """Backpropagate the NFT objective at an explicit number of time points.

        The explicit count lets an OPSD diagnostic add the complete matched NFT
        objective without relabeling OPSD's canonical single query-state fit.
        """
        if timestep_count <= 0:
            raise ValueError("NFT auxiliary timestep count must be positive")
        if not math.isfinite(loss_multiplier) or loss_multiplier <= 0:
            raise ValueError("NFT auxiliary loss multiplier must be finite and positive")
        resolved_beta = self.config.beta if beta is None else float(beta)
        resolved_kl_weight = self.config.kl_weight if kl_weight is None else float(kl_weight)
        if not math.isfinite(resolved_beta) or resolved_beta <= 0:
            raise ValueError("NFT auxiliary beta must be finite and positive")
        if not math.isfinite(resolved_kl_weight) or resolved_kl_weight < 0:
            raise ValueError("NFT auxiliary KL weight must be finite and nonnegative")
        generator = torch.Generator(device=self.accelerator.device).manual_seed(
            candidate_seed ^ 0x5F3759DF
        )
        timesteps, scheduler_sigmas, _ = stratified_scheduler_points(
            self.adapter.training_timesteps,
            self.adapter.training_sigmas,
            count=timestep_count,
            minimum=self.config.timestep_min,
            maximum=self.config.timestep_max,
            generator=generator,
            device=clean.device,
        )
        candidates = int(getattr(self.config, "candidates_per_condition", 6))
        world_size = int(getattr(self.config, "world_size", 6))
        local_candidates = candidates // world_size
        loss_scale = accumulation_scale(
            self.config.conditions_per_update * local_candidates,
            timestep_count,
        )
        selected_reward_index = rank if reward_index is None else int(reward_index)
        prepare = getattr(self.adapter, "prepare_velocity_context", None)
        prepared = prepare(row, clean) if prepare is not None else None
        loss_values = []
        for timestep, scheduler_sigma in zip(
            timesteps.split(1), scheduler_sigmas.split(1), strict=True
        ):
            noise = torch.randn(
                clean.shape,
                generator=generator,
                device=clean.device,
                dtype=clean.dtype,
            )
            sigma = scheduler_sigma.reshape(1, *([1] * (clean.ndim - 1))).to(clean)
            noisy = (1 - sigma) * clean + sigma * noise
            extra = {"prepared": prepared} if prepared is not None else {}
            old = self.adapter.predict_velocity("old", row, clean, noisy, timestep, **extra)
            reference = self.adapter.predict_velocity(
                "reference", row, clean, noisy, timestep, **extra
            )
            current = self.adapter.predict_velocity("current", row, clean, noisy, timestep, **extra)
            if self.update == 0 and not initialization_checked:
                if not (
                    torch.allclose(current, old, atol=1.0e-5, rtol=1.0e-5)
                    and torch.allclose(current, reference, atol=1.0e-5, rtol=1.0e-5)
                ):
                    raise RuntimeError(
                        "current/old/reference are not identical at RL initialization"
                    )
                initialization_checked = True
            loss, metrics = nft_loss(
                current_velocity=current,
                old_velocity=old,
                reference_velocity=reference,
                noisy_latents=noisy,
                clean_latents=clean,
                timesteps=scheduler_sigma,
                optimality=optimality[selected_reward_index : selected_reward_index + 1],
                beta=resolved_beta,
                kl_weight=resolved_kl_weight,
            )
            self.accelerator.backward(loss * loss_scale * loss_multiplier)
            loss_values.append(float(metrics["total_loss"]))
        if len(loss_values) != timestep_count:
            raise RuntimeError("directional group did not cover every training timestep")
        return loss_values, initialization_checked

    def _directional_evaluations_per_group(self) -> int:
        return self.config.train_timesteps_per_sample

    def _rollout_policy_state(self) -> str:
        return "old"

    def _deployment_policy_state(self) -> str:
        """Return the algorithm's inference state for monitoring and export evidence."""

        # The public ImageReward ReFL implementation validates the directly
        # optimized LoRA/UNet. It does not enable an EMA. DiffusionNFT keeps
        # its original current-policy EMA deployment contract.
        return "current" if getattr(self.config, "algorithm", None) == "refl" else "ema"

    def _sampler_outer_iteration(self) -> int:
        return self.update

    def _prepare_optimizer_for_update(self) -> bool:
        """Apply an explicitly configured phase boundary before accumulating gradients."""

        return False

    def _capture_deferred_directional_state(self) -> Any:
        """Capture subclass state needed to replay one group after update-global stats exist."""

        return None

    def _restore_deferred_directional_state(self, state: Any) -> None:
        if state is not None:
            raise RuntimeError("runner cannot restore deferred directional state")

    def run(self, max_updates: int | None = None, *, finalize: bool = True) -> None:
        target = min(max_updates or self.config.max_updates, self.config.max_updates)
        if target <= self.update:
            raise ValueError("target update must exceed restored update")
        self._on_run_start()
        if self.update == 0:
            self.save("pre-rl")
        started = time.time()
        while self.update < target:
            optimizer_state_reset = self._prepare_optimizer_for_update()
            self.optimizer.zero_grad(set_to_none=True)
            before_current = self.adapter.current_state()
            before_ema = self.adapter.ema_state_dict()
            reward_means: list[float] = []
            loss_values: list[float] = []
            directional_groups = 0
            timestep_evaluations = 0
            initialization_checked = False
            live_schedule_lengths: list[int] = []
            advantage_mode = (self.config.raw.get("opsd") or {}).get(
                "advantage_mode", "legacy_matched_optimality"
            )
            defer_for_global_std = (
                self.config.algorithm == "opsd" and advantage_mode == "official_global_std"
            )
            deferred_groups: list[dict[str, Any]] = []
            update_global_reward_std: float | None = None
            for _ in range(self.config.conditions_per_update):
                group = self.sampler.next_group(self._sampler_outer_iteration())
                world = self.accelerator.num_processes
                if len(group) % world:
                    raise RuntimeError("candidate group must divide evenly across policy ranks")
                local_items = group[self.accelerator.process_index :: world]
                if not local_items:
                    raise RuntimeError("candidate group assigned no sample to a policy rank")
                row = self.rows_by_id[local_items[0]["condition_id"]]
                local_records: list[dict[str, Any]] = []
                reward_waves: list[Tensor] = []
                for item in local_items:
                    if item["condition_id"] != local_items[0]["condition_id"]:
                        raise RuntimeError("candidate group mixed multiple conditions")
                    clean = self.adapter.sample_clean(
                        row,
                        item["candidate_seed"],
                        state=self._rollout_policy_state(),
                    )
                    live_schedule_lengths.append(len(self.adapter.scheduler.timesteps))
                    candidate = self._candidate_for_reward(clean)
                    wave_rewards = self._score_group(row, candidate)
                    if wave_rewards.shape != (world,):
                        raise RuntimeError("candidate reward wave must contain one score per rank")
                    reward_waves.append(wave_rewards.detach().clone())
                    local_records.append(
                        {
                            "clean": clean.detach().clone(),
                            "candidate_seed": item["candidate_seed"],
                            "reward_index": int(item["candidate_index"]),
                            "state": (
                                self._capture_deferred_directional_state()
                                if defer_for_global_std
                                else None
                            ),
                        }
                    )
                rewards = torch.cat(reward_waves)
                if rewards.numel() != self.config.candidates_per_condition:
                    raise RuntimeError("logical candidate group is incomplete")
                reward_means.append(float(rewards.mean()))
                self.groups_processed += 1
                self.reward_count += int(rewards.numel())
                self.reward_sum += float(rewards.double().sum())
                self.reward_sum_squares += float(rewards.double().square().sum())
                advantages, optimality, zero_std = group_optimality(
                    rewards, self._running_moments_for_group(row)
                )
                self.positive_branches += int((advantages > 0).sum())
                self.negative_branches += int((advantages < 0).sum())
                self.neutral_branches += int((advantages == 0).sum())
                if zero_std:
                    self.zero_std_groups += 1
                    if self._skip_zero_std():
                        continue
                rank = self.accelerator.process_index
                if defer_for_global_std:
                    deferred_groups.append(
                        {
                            "row": row,
                            "rewards": rewards.detach().clone(),
                            "optimality": optimality.detach().clone(),
                            "group_index": self.groups_processed,
                            "local_records": local_records,
                        }
                    )
                    continue
                if len(local_records) != 1:
                    raise RuntimeError(
                        "multi-candidate-per-rank groups require official global advantages"
                    )
                record = local_records[0]
                group_losses, initialization_checked = self._backward_directional_group(
                    row=row,
                    clean=record["clean"],
                    advantages=None,
                    optimality=optimality,
                    rank=rank,
                    reward_index=record["reward_index"],
                    candidate_seed=record["candidate_seed"],
                    initialization_checked=initialization_checked,
                )
                loss_values.extend(group_losses)
                timestep_evaluations += len(group_losses)
                directional_groups += 1
            if defer_for_global_std:
                flat_update_rewards = torch.cat([entry["rewards"] for entry in deferred_groups])
                update_global_reward_std = float(flat_update_rewards.std(unbiased=False))
                official = official_global_advantages(
                    [entry["rewards"] for entry in deferred_groups]
                )
                for entry, group_advantages in zip(deferred_groups, official, strict=True):
                    for record in entry["local_records"]:
                        self._restore_deferred_directional_state(record["state"])
                        group_losses, initialization_checked = self._backward_directional_group(
                            row=entry["row"],
                            clean=record["clean"],
                            advantages=group_advantages,
                            optimality=entry["optimality"],
                            rank=self.accelerator.process_index,
                            reward_index=record["reward_index"],
                            candidate_seed=record["candidate_seed"],
                            initialization_checked=initialization_checked,
                            group_index=entry["group_index"],
                            global_reward_std=update_global_reward_std,
                        )
                        loss_values.extend(group_losses)
                        timestep_evaluations += len(group_losses)
                        directional_groups += 1
            expected_timestep_evaluations = (
                directional_groups * self._directional_evaluations_per_group()
            )
            if timestep_evaluations != expected_timestep_evaluations:
                raise RuntimeError(
                    "training timestep accumulation mismatch: "
                    f"expected {expected_timestep_evaluations}, got {timestep_evaluations}"
                )
            optimizer_stepped = directional_groups > 0
            gradient_norm = 0.0
            next_update = self.update + 1
            ema_decay = official_current_policy_ema_decay(next_update)
            if optimizer_stepped:
                maximum_norm = (
                    self.config.gradient_clip if self.config.gradient_clip > 0 else float("inf")
                )
                gradient_norm = float(
                    self.accelerator.clip_grad_norm_(
                        self.adapter.current_parameters(), maximum_norm
                    )
                )
                if not math.isfinite(gradient_norm) or gradient_norm <= 0:
                    raise RuntimeError("optimizer gradient norm is non-finite or zero")
                self.gradient_norm_count += 1
                self.gradient_norm_sum += gradient_norm
                self.gradient_norm_max = max(self.gradient_norm_max, gradient_norm)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer_updates += 1
                self.adapter.update_ema(ema_decay)
            decay = official_old_policy_decay(next_update)
            soft_update_(
                list(self.adapter.old_state.values()),
                [value.detach() for value in self.adapter.current_parameters()],
                decay,
            )
            # Never call AdamW for an all-zero update: existing momentum could
            # move parameters even though every condition had zero advantage.
            self.optimizer.zero_grad(set_to_none=True)
            self.update += 1
            telemetry = build_update_telemetry(
                update=self.update,
                before=before_current,
                after=self.adapter.current_state(),
                before_ema=before_ema,
                ema=self.adapter.ema_state_dict(),
                gradient_norm=gradient_norm,
                old_policy_decay=decay,
                current_policy_ema_decay=ema_decay,
                optimizer_stepped=optimizer_stepped,
                directional_groups=directional_groups,
                timestep_evaluations=timestep_evaluations,
            )
            telemetry.update(
                {
                    "training_schedule_length": len(self.adapter.training_timesteps),
                    "live_schedule_length_min": min(live_schedule_lengths),
                    "live_schedule_length_max": max(live_schedule_lengths),
                    "optimizer_state_reset": optimizer_state_reset,
                }
            )
            if update_global_reward_std is not None:
                telemetry.update(
                    {
                        "advantage_mode": "official_global_std",
                        "update_global_reward_std": update_global_reward_std,
                    }
                )
            gathered_telemetry: list[dict[str, Any] | None] = [
                None for _ in range(self.accelerator.num_processes)
            ]
            torch.distributed.all_gather_object(gathered_telemetry, telemetry)
            if any(value != telemetry for value in gathered_telemetry):
                raise RuntimeError("policy ranks disagree on optimizer telemetry")
            self.update_telemetry_count += 1
            self.last_update_telemetry = telemetry
            if self.accelerator.is_main_process:
                with (self.config.output_dir / "update-telemetry.jsonl").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(telemetry, sort_keys=True) + "\n")
                print(
                    f"[rl] update={self.update} groups={self.config.conditions_per_update} "
                    f"reward_mean={sum(reward_means) / len(reward_means):.3f} "
                    f"loss_mean={sum(loss_values) / max(len(loss_values), 1):.6f} "
                    f"directional_groups={directional_groups} "
                    f"timesteps={timestep_evaluations} "
                    f"grad_norm={gradient_norm:.6g} old_decay={decay:.6f} "
                    f"ema_decay={ema_decay:.6f} "
                    f"optimizer_step={str(optimizer_stepped).lower()}",
                    flush=True,
                )
            if self._on_update_end():
                self.save("early-stop")
                break
            if self.update % self.config.save_every_updates == 0:
                self.save(f"update-{self.update}")
        expected_requests = self.groups_processed * self.config.candidates_per_condition
        if self.reward_watermark != expected_requests:
            raise RuntimeError(
                "reward watermark mismatch: "
                f"expected {expected_requests}, got {self.reward_watermark}"
            )
        if not finalize:
            if self.update >= self.config.max_updates:
                raise ValueError("a complete run must write its terminal artifacts")
            self.accelerator.wait_for_everyone()
            return
        post_checkpoint = self.save("post-rl")
        self.export_teacher_bundle(
            post_checkpoint,
            self.config.output_dir / "post-rl-teacher",
        )
        accelerator_device = torch.device(self.accelerator.device)
        local_peak_memory = (
            int(torch.cuda.max_memory_allocated(accelerator_device))
            if torch.cuda.is_available() and accelerator_device.type == "cuda"
            else 0
        )
        peak_memory_by_rank: list[int | None] = [
            None for _ in range(self.accelerator.num_processes)
        ]
        torch.distributed.all_gather_object(peak_memory_by_rank, local_peak_memory)
        if self.accelerator.is_main_process:
            elapsed = time.time() - started
            reward_variance = 0.0
            if self.reward_count > 1:
                reward_variance = max(
                    0.0,
                    (
                        self.reward_sum_squares
                        - self.reward_sum * self.reward_sum / self.reward_count
                    )
                    / (self.reward_count - 1),
                )
            branch_count = self.positive_branches + self.negative_branches + self.neutral_branches
            report = {
                "run_metadata": self._metadata(),
                "updates": self.update,
                "conditions_per_update": self.config.conditions_per_update,
                "candidates_per_condition": self.config.candidates_per_condition,
                "elapsed_seconds": elapsed,
                "reward_requests": self.reward_watermark,
                "reward_mean": self.reward_sum / max(self.reward_count, 1),
                "reward_variance": reward_variance,
                "reward_std": reward_variance**0.5,
                "groups_processed": self.groups_processed,
                "zero_std_group_ratio": self.zero_std_groups / max(self.groups_processed, 1),
                "branch_split": {
                    "positive": self.positive_branches,
                    "negative": self.negative_branches,
                    "neutral": self.neutral_branches,
                    "positive_ratio": self.positive_branches / max(branch_count, 1),
                    "negative_ratio": self.negative_branches / max(branch_count, 1),
                    "neutral_ratio": self.neutral_branches / max(branch_count, 1),
                },
                "optimizer_updates": self.optimizer_updates,
                "last_update_telemetry": self.last_update_telemetry,
                "gradient_norm": {
                    "count": self.gradient_norm_count,
                    "mean": self.gradient_norm_sum / max(self.gradient_norm_count, 1),
                    "max": self.gradient_norm_max,
                },
                "throughput_reward_requests_per_second": self.reward_watermark
                / max(elapsed, 1.0e-9),
                "reward_client": self.client.stats(),
                "peak_memory_bytes_by_rank": [
                    int(value) for value in peak_memory_by_rank if value is not None
                ],
                "checkpoint": {
                    "path": str(post_checkpoint),
                    "size_bytes": post_checkpoint.stat().st_size,
                },
                "save_resume_equivalent": False,
                **self._run_report_fields(),
            }
            (self.config.output_dir / "RUN_REPORT.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n"
            )


def validate_rl_inputs(config: RLConfig, *, require_files: bool) -> None:
    teacher = load_teacher_config(config.teacher_config)
    if (teacher.route, teacher.backbone) != (config.route, config.backbone):
        raise ValueError("RL config does not match its teacher config")
    if config.condition_pool_adapter == T2I_CONDITION_POOL_ADAPTER:
        from src.teacher.data import load_train_release

        if (
            teacher.input_mode != "t2i"
            or teacher.external_edit_sources
            or teacher.external_multi_sources
            or teacher.external_parquet_edit_sources
            or teacher.external_parquet_multi_sources
            or len(teacher.dataset_sources) != 1
            or teacher.dataset_sources[0].dataset_dir != teacher.dataset_dir
        ):
            raise ValueError("T2I RL requires one immutable prompt-only train release")
        descriptor = "PUBLIC_DATASET.json" if (teacher.dataset_dir / "PUBLIC_DATASET.json").is_file() else "RELEASE.json"
        expected_manifest = (teacher.dataset_dir / descriptor).resolve()
        if config.dataset_manifest.resolve() != expected_manifest:
            raise ValueError("T2I RL dataset_manifest must be the teacher train RELEASE.json")
        if require_files:
            release = load_train_release(teacher.dataset_dir, teacher.route)
            if release.release_json_sha256 != config.dataset_manifest_sha256:
                raise ValueError("T2I RL release metadata hash mismatch")
    if require_files:
        for path in (
            config.dataset_manifest,
            config.reference_checkpoint,
            config.teacher_config,
        ):
            if not path.exists():
                raise FileNotFoundError(path)
        actual = file_sha256(config.dataset_manifest)
        if actual != config.dataset_manifest_sha256:
            raise ValueError("RL dataset manifest hash mismatch")
