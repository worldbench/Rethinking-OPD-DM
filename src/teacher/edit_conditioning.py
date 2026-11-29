"""Shared native edit-conditioning contract for teacher training and inference."""

from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class ResizeMetadata:
    reference_index: int
    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    role: str


@dataclass(frozen=True)
class TokenOffset:
    kind: str
    reference_index: int | None
    start: int
    end: int
    content_end: int


@dataclass(frozen=True)
class EditConditionBatch:
    """Pixel-space contract shared by training and generation."""

    target_image: torch.Tensor
    condition_images: tuple[torch.Tensor, ...]
    reference_roles: tuple[str, ...]
    instruction: str
    prompt: str
    resize_metadata: tuple[ResizeMetadata, ...]

    def validate(self, *, max_references: int, condition_pixel_budget: int) -> None:
        if self.target_image.ndim != 4 or self.target_image.shape[0] != 1:
            raise ValueError("target_image must be BCHW with batch size one")
        if not (
            len(self.condition_images) == len(self.reference_roles) == len(self.resize_metadata)
        ):
            raise ValueError("condition/order/role/resize metadata lengths differ")
        if len(self.condition_images) > max_references:
            raise ValueError("Too many condition images")
        pixels = 0
        for index, (image, metadata) in enumerate(zip(self.condition_images, self.resize_metadata)):
            if image.ndim != 4 or image.shape[0] != 1:
                raise ValueError("condition_images must contain BCHW tensors")
            if metadata.reference_index != index:
                raise ValueError("Reference indices must be contiguous and ordered")
            pixels += int(image.shape[-2] * image.shape[-1])
        if pixels > condition_pixel_budget:
            raise ValueError(
                f"Condition pixel budget exceeded: {pixels} > {condition_pixel_budget}"
            )


@dataclass(frozen=True)
class EncodedEditCondition:
    target_latent: torch.Tensor
    condition_latents: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class PackedEditCondition:
    """Latent/token packing metadata; target is always the final segment."""

    noisy_target: torch.Tensor
    condition_latents: tuple[torch.Tensor, ...]
    reference_roles: tuple[str, ...]
    resize_metadata: tuple[ResizeMetadata, ...]
    token_offsets: tuple[TokenOffset, ...]
    image_noise_mask: tuple[int, ...]
    prompt: str
    prompt_variants: tuple[str, ...] = ()

    @property
    def target_token_offset(self) -> TokenOffset:
        return self.token_offsets[-1]

    def card_metadata(self) -> dict[str, Any]:
        return {
            "condition_order": list(range(len(self.condition_latents))),
            "reference_roles": list(self.reference_roles),
            "resize_metadata": [asdict(item) for item in self.resize_metadata],
            "token_offsets": [asdict(item) for item in self.token_offsets],
            "image_noise_mask": list(self.image_noise_mask),
            "target_is_last": True,
        }


def _vae_latent(vae, pixels: torch.Tensor, *, sample: bool, generator=None) -> torch.Tensor:
    distribution = vae.encode(pixels).latent_dist
    latent = distribution.sample(generator=generator) if sample else distribution.mode()
    shift = getattr(vae.config, "shift_factor", 0.0) or 0.0
    scale = getattr(vae.config, "scaling_factor", 1.0) or 1.0
    return (latent - shift) * scale


def encode_edit_condition(
    vae,
    batch: EditConditionBatch,
    *,
    device: torch.device,
    dtype: torch.dtype,
    target_sample: bool,
    generator: torch.Generator | None = None,
) -> EncodedEditCondition:
    """VAE-encode target and every condition separately; all VAE outputs are detached."""
    vae_dtype = getattr(vae, "dtype", dtype)
    with torch.no_grad():
        target = _vae_latent(
            vae,
            batch.target_image.to(device=device, dtype=vae_dtype),
            sample=target_sample,
            generator=generator,
        ).to(dtype=dtype)
        conditions = tuple(
            _vae_latent(
                vae,
                image.to(device=device, dtype=vae_dtype),
                sample=False,
            )
            .to(dtype=dtype)
            .detach()
            for image in batch.condition_images
        )
    return EncodedEditCondition(target_latent=target.detach(), condition_latents=conditions)


def _token_count(latent: torch.Tensor, patch_size: int) -> int:
    height, width = latent.shape[-2:]
    if height % patch_size or width % patch_size:
        raise ValueError(f"Latent shape {latent.shape[-2:]} is not patch-aligned")
    return height // patch_size * (width // patch_size)


def pack_edit_condition(
    batch: EditConditionBatch,
    encoded: EncodedEditCondition,
    noisy_target: torch.Tensor,
    *,
    patch_size: int,
    sequence_multiple: int = 1,
) -> PackedEditCondition:
    """Pack ordered clean condition segments followed by the sole noisy target segment."""
    if noisy_target.shape != encoded.target_latent.shape:
        raise ValueError("noisy target and target latent shapes differ")
    if sequence_multiple <= 0:
        raise ValueError("sequence_multiple must be positive")
    cursor = 0
    offsets = []
    for index, latent in enumerate(encoded.condition_latents):
        count = _token_count(latent, patch_size)
        padded_count = math.ceil(count / sequence_multiple) * sequence_multiple
        offsets.append(
            TokenOffset("condition", index, cursor, cursor + padded_count, cursor + count)
        )
        cursor += padded_count
    target_count = _token_count(noisy_target, patch_size)
    padded_target_count = math.ceil(target_count / sequence_multiple) * sequence_multiple
    offsets.append(
        TokenOffset("target", None, cursor, cursor + padded_target_count, cursor + target_count)
    )
    return PackedEditCondition(
        noisy_target=noisy_target,
        condition_latents=encoded.condition_latents,
        reference_roles=batch.reference_roles,
        resize_metadata=batch.resize_metadata,
        token_offsets=tuple(offsets),
        image_noise_mask=tuple([0] * len(encoded.condition_latents) + [1]),
        prompt=batch.prompt,
    )


def assert_zimage_omni_capability(transformer) -> None:
    parameters = inspect.signature(transformer.forward).parameters
    required = {"x", "t", "cap_feats", "siglip_feats", "image_noise_mask"}
    missing = required.difference(parameters)
    if missing:
        raise RuntimeError(f"Pinned Z-Image transformer lacks omni arguments: {sorted(missing)}")
    if getattr(transformer.config, "siglip_feat_dim", None) is not None:
        raise RuntimeError("Original Z-Image must use the no-SigLIP omni branch")


def encode_zimage_omni_prompt(
    pipe,
    prompt: str,
    *,
    num_condition_images: int,
    device: torch.device,
    max_sequence_length: int,
) -> list[list[torch.Tensor]]:
    """Official ZImageOmniPipeline prompt segmentation without requiring Omni weights."""
    if num_condition_images <= 0:
        raise ValueError("Omni prompt encoding requires at least one condition")
    prompt_parts = ["<|im_start|>user\n<|vision_start|>"]
    prompt_parts += ["<|vision_end|><|vision_start|>"] * (num_condition_images - 1)
    prompt_parts += [
        "<|vision_end|>" + prompt + "<|im_end|>\n<|im_start|>assistant\n<|vision_start|>"
    ]
    prompt_parts += ["<|vision_end|><|im_end|>"]
    text_inputs = pipe.tokenizer(
        prompt_parts,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    masks = text_inputs.attention_mask.to(device).bool()
    embeddings = pipe.text_encoder(
        input_ids=input_ids,
        attention_mask=masks,
        output_hidden_states=True,
    ).hidden_states[-2]
    return [[embeddings[index][masks[index]] for index in range(len(prompt_parts))]]


class SD35EditTransformer(nn.Module):
    """Minimal native multi-image token adapter around an SD3.5 MMDiT transformer."""

    def __init__(self, base: nn.Module, *, max_references: int = 10):
        super().__init__()
        self.base = base
        dimension = int(base.inner_dim)
        self.segment_embedding = nn.Parameter(torch.zeros(2, dimension))
        self.reference_index_embedding = nn.Parameter(torch.zeros(max_references, dimension))
        self.max_references = max_references

    @property
    def config(self):
        return self.base.config

    def enable_gradient_checkpointing(self):
        return self.base.enable_gradient_checkpointing()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.LongTensor,
        block_controlnet_hidden_states: list | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
        skip_layers: list[int] | None = None,
        condition_latents: Sequence[torch.Tensor] | None = None,
        **kwargs,
    ):
        if not condition_latents:
            return self.base(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled_projections,
                timestep=timestep,
                block_controlnet_hidden_states=block_controlnet_hidden_states,
                joint_attention_kwargs=joint_attention_kwargs,
                return_dict=return_dict,
                skip_layers=skip_layers,
                **kwargs,
            )
        if len(condition_latents) > self.max_references:
            raise ValueError("Too many SD3.5 edit references")
        return self._forward_edit(
            hidden_states=hidden_states,
            condition_latents=condition_latents,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            block_controlnet_hidden_states=block_controlnet_hidden_states,
            joint_attention_kwargs=joint_attention_kwargs,
            return_dict=return_dict,
            skip_layers=skip_layers,
        )

    def _forward_edit(
        self,
        *,
        hidden_states,
        condition_latents,
        encoder_hidden_states,
        pooled_projections,
        timestep,
        block_controlnet_hidden_states,
        joint_attention_kwargs,
        return_dict,
        skip_layers,
    ):
        base = self.base
        height, width = hidden_states.shape[-2:]
        target_tokens = base.pos_embed(hidden_states).contiguous()
        target_tokens = target_tokens + self.segment_embedding[1].to(target_tokens.dtype)
        pieces = []
        for index, latent in enumerate(condition_latents):
            tokens = base.pos_embed(latent).contiguous()
            tokens = tokens + self.segment_embedding[0].to(tokens.dtype)
            tokens = tokens + self.reference_index_embedding[index].to(tokens.dtype)
            pieces.append(tokens)
        target_start = sum(tokens.shape[1] for tokens in pieces)
        hidden_states = torch.cat([*pieces, target_tokens], dim=1)
        temb = base.time_text_embed(timestep, pooled_projections)
        encoder_hidden_states = base.context_embedder(encoder_hidden_states)
        joint_attention_kwargs = joint_attention_kwargs or {}

        for index, block in enumerate(base.transformer_blocks):
            if skip_layers is not None and index in skip_layers:
                continue
            if torch.is_grad_enabled() and getattr(base, "gradient_checkpointing", False):
                encoder_hidden_states, hidden_states = base._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    joint_attention_kwargs,
                )
            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
            if block_controlnet_hidden_states is not None and not getattr(
                block, "context_pre_only", False
            ):
                interval = len(base.transformer_blocks) / len(block_controlnet_hidden_states)
                hidden_states = (
                    hidden_states + block_controlnet_hidden_states[int(index / interval)]
                )

        hidden_states = base.norm_out(hidden_states, temb)
        hidden_states = base.proj_out(hidden_states)
        hidden_states = hidden_states[:, target_start:]
        patch_size = base.config.patch_size
        out_channels = base.out_channels
        hidden_states = hidden_states.reshape(
            hidden_states.shape[0],
            height // patch_size,
            width // patch_size,
            patch_size,
            patch_size,
            out_channels,
        )
        hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
        output = hidden_states.reshape(hidden_states.shape[0], out_channels, height, width)
        if not return_dict:
            return (output,)
        try:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=output)
        except ImportError:  # CPU unit tests do not require Diffusers.
            return {"sample": output}


def edit_adapter_state_dict(model: SD35EditTransformer) -> dict[str, torch.Tensor]:
    return {
        "segment_embedding": model.segment_embedding.detach().cpu().contiguous(),
        "reference_index_embedding": model.reference_index_embedding.detach().cpu().contiguous(),
    }


def save_edit_adapter(model: SD35EditTransformer, path: Path) -> str:
    from safetensors.torch import save_file

    save_file(edit_adapter_state_dict(model), str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def load_edit_adapter(model: SD35EditTransformer, path: Path) -> str:
    from safetensors.torch import load_file

    state = load_file(str(path), device="cpu")
    model.segment_embedding.data.copy_(state["segment_embedding"])
    model.reference_index_embedding.data.copy_(state["reference_index_embedding"])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_edit_adapter_average(
    model: SD35EditTransformer, paths: tuple[str | Path, ...]
) -> None:
    """Load the equal-weight mean of multiple native edit adapters."""

    from safetensors.torch import load_file

    if len(paths) < 2:
        raise ValueError("Edit-adapter averaging requires at least two paths")
    states = tuple(load_file(str(Path(path)), device="cpu") for path in paths)
    required = {"segment_embedding", "reference_index_embedding"}
    if any(set(state) != required for state in states):
        raise ValueError("Edit-adapter keys differ from the native SD3.5 adapter contract")
    for name in required:
        if len({tuple(state[name].shape) for state in states}) != 1:
            raise ValueError(f"Edit-adapter tensor shapes differ: {name}")
    count = float(len(states))
    model.segment_embedding.data.copy_(
        sum(state["segment_embedding"].float() for state in states)
        .div(count)
        .to(model.segment_embedding.dtype)
    )
    model.reference_index_embedding.data.copy_(
        sum(state["reference_index_embedding"].float() for state in states)
        .div(count)
        .to(model.reference_index_embedding.dtype)
    )
