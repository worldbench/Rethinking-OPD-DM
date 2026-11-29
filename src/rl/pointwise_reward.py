"""One-target InternVL reward with identical discrete and differentiable score heads.

There is no candidate-grid path. Every source/reference/target remains a separate
448-pixel letterboxed image. The frozen 38B model's *next* token after ``{"score": ``
provides both constrained greedy JSON (A) and E[score | token in 1..5] (B/C).
Score-token probability mass against the full vocabulary is always reported.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import inspect
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from src.rl.reward_rubric import (
    DEFAULT_PROTOCOL_SHA256,
    DEFAULT_RUBRIC,
    DEFAULT_RUBRIC_SHA256,
    SCORE_PREFIX,
    protocol_sha256,
    rubric_sha256,
)

MODEL_ID = "OpenGVLab/InternVL3_5-38B"
MODEL_REVISION = "de99855be3642cd44fe97c9b72d70e5ce2c07f69"
# Exactly ONE trailing space in SCORE_PREFIX is intentional. On real failed
# requests, InternVL assigned >0.9999 probability to this formatting token after
# the bare colon, leaving digit mass below the unchanged 1e-4 threshold.
IMAGE_TOKEN = "<IMG_CONTEXT>"
TILE_SIZE = 448
RUBRIC = DEFAULT_RUBRIC


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


RUBRIC_SHA256 = DEFAULT_RUBRIC_SHA256
PROTOCOL_SHA256 = DEFAULT_PROTOCOL_SHA256
ComputeDtype = Literal[
    "bfloat16",
    "float32",
    "float32_tf32",
    "bfloat16_fp32_head",
    "float16_fp32_head",
    "float16_llm_fp32_vision_head",
    "float16_vision_fp32_llm_head",
]
MIXED_PRECISION_CONTRACT = "bf16-body-fp32-full-vocab-head-v1"
FP16_MIXED_PRECISION_CONTRACT = "fp16-body-fp32-full-vocab-head-v1"
SPLIT_FP16_PRECISION_CONTRACT = "fp32-vit-fp16-projector-llm-fp32-head-v1"
VISION_FP16_PRECISION_CONTRACT = "fp16-vit-fp32-projector-llm-head-v1"
TF32_PRECISION_CONTRACT = "fp32-weights-tf32-matmul-v1"
CPU_FP32_HEAD_CONTRACT = "full-vocab-fp32-cpu-linear-autograd-v1"


def _resolve_compute_dtype(name: str) -> torch.dtype:
    if name not in (
        "bfloat16",
        "float32",
        "float32_tf32",
        "bfloat16_fp32_head",
        "float16_fp32_head",
        "float16_llm_fp32_vision_head",
        "float16_vision_fp32_llm_head",
    ):
        raise ValueError(
            "compute_dtype must be bfloat16, float32, float32_tf32, "
            "bfloat16_fp32_head, float16_fp32_head, "
            "float16_llm_fp32_vision_head, or float16_vision_fp32_llm_head"
        )
    if name in ("float32", "float32_tf32", "float16_vision_fp32_llm_head"):
        return torch.float32
    return (
        torch.float16
        if name in {"float16_fp32_head", "float16_llm_fp32_vision_head"}
        else torch.bfloat16
    )


def _configure_compute_dtype(name: str) -> torch.dtype:
    dtype = _resolve_compute_dtype(name)
    if name in (
        "float32", "bfloat16_fp32_head", "float16_fp32_head",
        "float16_llm_fp32_vision_head",
        "float16_vision_fp32_llm_head",
    ):
        # Retain checkpoint values; FP32 is either diagnostic-only or head-only.
        # Set these BEFORE allocating weights / creating CUDA handles.
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif name == "float32_tf32":
        # Keep exact FP32 checkpoint weights while allowing TensorFloat-32 tensor
        # cores for matmul/convolution. This is separately attested and accepted
        # only after a real FP32 gradient-direction parity probe.
        os.environ["NVIDIA_TF32_OVERRIDE"] = "1"
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return dtype


def _precision_state() -> dict[str, Any]:
    return {
        "tf32_matmul_allowed": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn_allowed": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
    }


def _dtype_summary(parameters: Sequence[Tensor]) -> str:
    dtypes = {str(p.dtype) for p in parameters if p.is_floating_point()}
    return next(iter(dtypes)) if len(dtypes) == 1 else "mixed" if dtypes else "unloaded"


def enable_fp32_lm_head(model: nn.Module) -> None:
    """Keep Qwen3/Accelerate dispatch intact; replace only the linear arithmetic.

    Qwen3 calls ``lm_head(hidden_states[:, slice_indices, :])``. Accelerate's
    installed forward calls ``_old_forward`` between pre/post device hooks. We
    retain that same module and hook wrapper, and patch this inner callable.
    No output cast can recover information lost to a BF16 vocabulary projection.
    """
    head = model.language_model.lm_head
    if getattr(head, "_pointwise_fp32_head", False):
        return
    if type(head) is not nn.Linear or head.weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("mixed precision requires an original BF16/FP16 nn.Linear lm_head")
    body_dtype = head.weight.dtype
    if head.weight.device.type == "meta":
        raise ValueError("FP32 head does not support meta/offloaded weights")
    hook = getattr(head, "_hf_hook", None)
    pending = [hook] if hook is not None else []
    while pending:
        item = pending.pop()
        if getattr(item, "offload", False) or getattr(item, "no_grad", False):
            raise ValueError("FP32 head requires differentiable, non-offloading device hooks")
        pending.extend(getattr(item, "hooks", ()))
    if hook is not None and not hasattr(head, "_old_forward"):
        raise ValueError("unrecognized Accelerate head hook: missing _old_forward")
    # Rebind ONLY head parameters, so even tied embeddings cannot upcast the body.
    head.weight = nn.Parameter(head.weight.detach().float(), requires_grad=False)
    if head.bias is not None:
        head.bias = nn.Parameter(head.bias.detach().float(), requires_grad=False)

    def project(hidden_states: Tensor) -> Tensor:
        if hidden_states.dtype != body_dtype:
            raise RuntimeError("mixed precision head received the wrong body hidden dtype")
        if head.weight.dtype != torch.float32:
            raise RuntimeError("FP32 head weight dtype drift")
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            # Full vocab, including non-rating tokens needed for probability mass.
            logits = F.linear(hidden_states.float(), head.weight, head.bias)
        if logits.dtype != torch.float32:
            raise RuntimeError("vocabulary projection must produce actual FP32 logits")
        return logits

    if hook is not None:
        head._old_forward = project
    else:
        head.forward = project
    head._pointwise_fp32_head = True


def enable_cpu_fp32_lm_head(model: nn.Module) -> None:
    """Execute the one-token full-vocabulary FP32 projection on CPU.

    The formal readout still materializes every vocabulary logit and therefore
    preserves the exact score-token mass denominator.  Only the independent head
    weight residency changes: moving it off GPU releases several GiB for the long
    MI2I prefix K/V cache.  The CPU copy in ``forward`` remains differentiable back
    to the final GPU hidden state and hence to the target image.
    """
    head = model.language_model.lm_head
    if getattr(head, "_pointwise_cpu_fp32_head", False):
        return
    if type(head) is not nn.Linear or head.weight.dtype != torch.float32:
        raise ValueError("CPU FP32 head requires the native full-FP32 linear head")
    embedding = model.language_model.get_input_embeddings()
    if head.weight is embedding.weight:
        raise ValueError("CPU FP32 head refuses a vocabulary weight tied to embeddings")
    hook = getattr(head, "_hf_hook", None)
    if hook is not None:
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(head, recurse=False)
    head.to(device="cpu", dtype=torch.float32)

    def project(hidden_states: Tensor) -> Tensor:
        if hidden_states.dtype != torch.float32 or head.weight.dtype != torch.float32:
            raise RuntimeError("CPU FP32 head received a non-FP32 operand")
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            return F.linear(hidden_states.to(device="cpu"), head.weight, head.bias)

    head.forward = project
    head._pointwise_cpu_fp32_head = True
    model._pointwise_cpu_fp32_head = True


def enable_fp16_visual_projector_bridge(model: nn.Module) -> None:
    """Cast pixel-shuffled FP32 ViT tokens to the frozen FP16 projector explicitly."""
    projector = model.mlp1
    if getattr(projector, "_pointwise_fp16_bridge", False):
        return
    parameters = [p for p in projector.parameters() if p.is_floating_point()]
    if not parameters or any(p.dtype != torch.float16 for p in parameters):
        raise ValueError("split precision requires an FP16 visual projector")
    original = projector.forward
    state = threading.local()

    @wraps(original)
    def bridged(value: Tensor, *args: Any, **kwargs: Any) -> Any:
        if value.dtype != torch.float32:
            raise RuntimeError("split precision projector did not receive FP32 ViT tokens")
        state.input_dtype = str(value.dtype)
        value = value.to(dtype=torch.float16)
        state.output_dtype = str(value.dtype)
        return original(value, *args, **kwargs)

    projector.forward = bridged
    projector._pointwise_bridge_state = state
    projector._pointwise_fp16_bridge = True


def enable_fp32_visual_projector_bridge(model: nn.Module) -> None:
    """Cast pixel-shuffled FP16 ViT tokens to the frozen FP32 projector explicitly."""
    projector = model.mlp1
    if getattr(projector, "_pointwise_fp32_bridge", False):
        return
    parameters = [p for p in projector.parameters() if p.is_floating_point()]
    if not parameters or any(p.dtype != torch.float32 for p in parameters):
        raise ValueError("vision-FP16 split precision requires an FP32 visual projector")
    original = projector.forward
    state = threading.local()

    @wraps(original)
    def bridged(value: Tensor, *args: Any, **kwargs: Any) -> Any:
        if value.dtype != torch.float16:
            raise RuntimeError("vision-FP16 projector did not receive FP16 ViT tokens")
        state.input_dtype = str(value.dtype)
        value = value.to(dtype=torch.float32)
        state.output_dtype = str(value.dtype)
        return original(value, *args, **kwargs)

    projector.forward = bridged
    projector._pointwise_bridge_state = state
    projector._pointwise_fp32_bridge = True


def _validate_text(text: str, name: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name} must be nonempty text")
    # Do not let task data inject visual slots or native chat delimiters.
    lowered = text.lower()
    if any(token in lowered for token in ("<img", "</img", "<image", "<|")):
        raise ValueError(f"{name} contains reserved image/chat delimiters")


@dataclass(frozen=True)
class PointwiseCondition:
    instruction: str
    source: Tensor | None = None
    references: tuple[Tensor, ...] = ()
    reference_roles: tuple[str, ...] = ()

    def validate(self) -> None:
        _validate_text(self.instruction, "instruction")
        if len(self.references) > 10:
            raise ValueError("at most 10 separate references are supported")
        if len(self.reference_roles) != len(self.references):
            raise ValueError("every reference requires exactly one role description")
        for role in self.reference_roles:
            _validate_text(role, "reference role")


@dataclass(frozen=True)
class PointwiseResult:
    score: Tensor
    expected_score: Tensor
    discrete_score: int
    score_probs: Tensor
    score_token_mass: Tensor
    json_text: str
    metadata: dict[str, Any]


PREFIX_KV_CACHE_CONTRACT = "target-last-readonly-prefix-cache-v1"


def _freeze_cache_layers(cache: Any) -> tuple[tuple[Tensor, Tensor], ...]:
    """Extract immutable layer K/V tensors across transformers 4.51+ Cache APIs."""
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        pairs = tuple(zip(cache.key_cache, cache.value_cache, strict=True))
    elif hasattr(cache, "layers"):
        pairs = tuple((layer.keys, layer.values) for layer in cache.layers)
    elif isinstance(cache, (tuple, list)):
        pairs = tuple((layer[0], layer[1]) for layer in cache)
    else:
        raise TypeError("language model returned an unsupported prefix Cache API")
    if not pairs or any(
        not isinstance(key, Tensor) or not isinstance(value, Tensor)
        or key.ndim != 4 or value.shape != key.shape or key.shape[-2] < 1
        for key, value in pairs
    ):
        raise ValueError("language model returned malformed prefix K/V tensors")
    # The cache was built under no_grad and will never be updated again. Retain its
    # final tensor storage instead of cloning every layer: cloning briefly doubles the
    # multi-GiB MI2I prefix cache and can OOM before the read-only suffix even starts.
    # ``detach`` is zero-copy, and the storage fingerprint below fails closed if a
    # future Cache implementation mutates one of these tensors.
    return tuple((key.detach(), value.detach()) for key, value in pairs)


def _readonly_prefix_cache(layers: tuple[tuple[Tensor, Tensor], ...], prefix_length: int):
    """Create a transformers Cache whose update is pure concatenation.

    Qwen's checkpointed decoder can call ``update`` again during backward. A
    DynamicCache would append the suffix twice; this object never mutates the
    cached prefix, so forward and recomputation see the same K/V sequence.
    """
    from transformers.cache_utils import Cache

    class ReadOnlyPrefixCache(Cache):
        def __init__(self) -> None:
            # Do not call Cache.__init__: its signature changed after 4.51.3.
            self.prefix_layers = layers
            self.prefix_length = prefix_length

        def __len__(self) -> int:
            return len(self.prefix_layers)

        def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
            return self.prefix_layers[index]

        @property
        def seen_tokens(self) -> int:
            return self.prefix_length

        @property
        def is_compileable(self) -> bool:
            return False

        @property
        def is_initialized(self) -> bool:
            return True

        @property
        def max_batch_size(self) -> int:
            return self.prefix_layers[0][0].shape[0]

        @property
        def max_cache_len(self) -> int | None:
            return None

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if not 0 <= layer_idx < len(self.prefix_layers):
                return 0
            return self.prefix_length

        def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
            return None

        def get_max_length(self) -> int | None:
            return None

        def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
            del new_seq_length
            return self.get_seq_length(layer_idx)

        def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
            return self.get_seq_length(layer_idx) + query_length, 0

        def update(
            self,
            key_states: Tensor,
            value_states: Tensor,
            layer_idx: int,
            *args: Any,
            **kwargs: Any,
        ) -> tuple[Tensor, Tensor]:
            if not 0 <= layer_idx < len(self.prefix_layers):
                raise IndexError("decoder requested an unknown prefix cache layer")
            prefix_key, prefix_value = self.prefix_layers[layer_idx]
            if (
                key_states.ndim != 4
                or value_states.shape != key_states.shape
                or key_states.shape[:2] != prefix_key.shape[:2]
                or key_states.shape[-1] != prefix_key.shape[-1]
                or key_states.device != prefix_key.device
                or value_states.device != prefix_value.device
                or key_states.dtype != prefix_key.dtype
                or value_states.dtype != prefix_value.dtype
            ):
                raise ValueError("decoder suffix K/V differs from cached prefix structure")
            cache_kwargs = kwargs.get("cache_kwargs")
            if cache_kwargs is None and args and isinstance(args[0], dict):
                cache_kwargs = args[0]
            position = None if cache_kwargs is None else cache_kwargs.get("cache_position")
            if position is not None:
                expected = torch.arange(
                    self.prefix_length,
                    self.prefix_length + key_states.shape[-2],
                    device=position.device,
                    dtype=position.dtype,
                )
                if position.shape != expected.shape or not torch.equal(position, expected):
                    raise ValueError("decoder cache_position differs from target suffix positions")
            return (
                torch.cat((prefix_key, key_states), dim=-2),
                torch.cat((prefix_value, value_states), dim=-2),
            )

        def reorder_cache(self, beam_idx: Tensor) -> None:
            del beam_idx
            raise RuntimeError("pointwise prefix cache does not support generation reordering")

    return ReadOnlyPrefixCache()


def _preallocated_prefix_cache(max_cache_len: int):
    """Create a grow-visible, fixed-storage Cache for frozen prefix construction.

    ``DynamicCache`` concatenates every layer's complete K/V tensor once per prefix
    block.  The retired shorter allocations fragment the last few hundred MiB of
    the full-FP32 scorer even though the final cache itself fits.  This cache
    allocates each layer's final storage on first use, writes only the native
    ``cache_position`` slice, and exposes only the initialized prefix.  Therefore
    Qwen sees the same K/V values and lengths without any repeated K/V allocation.
    """
    if type(max_cache_len) is not int or max_cache_len < 1:
        raise ValueError("preallocated prefix cache length must be positive")
    from transformers.cache_utils import Cache

    class PreallocatedPrefixCache(Cache):
        def __init__(self) -> None:
            # Cache.__init__ changed after transformers 4.51.3; this implementation
            # provides the complete interface used by the pinned Qwen3 forward.
            self.key_cache: list[Tensor | None] = []
            self.value_cache: list[Tensor | None] = []
            self.filled_lengths: list[int] = []
            self._max_cache_len = max_cache_len

        def __len__(self) -> int:
            return len(self.key_cache)

        def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
            key, value = self.key_cache[index], self.value_cache[index]
            if key is None or value is None:
                raise IndexError("prefix cache layer is not initialized")
            length = self.filled_lengths[index]
            return key[:, :, :length], value[:, :, :length]

        @property
        def seen_tokens(self) -> int:
            return self.get_seq_length()

        @property
        def is_compileable(self) -> bool:
            return False

        @property
        def is_initialized(self) -> bool:
            return bool(self.key_cache and self.key_cache[0] is not None)

        @property
        def max_batch_size(self) -> int:
            if not self.is_initialized:
                return 0
            return int(self.key_cache[0].shape[0])

        @property
        def max_cache_len(self) -> int:
            return self._max_cache_len

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if not 0 <= layer_idx < len(self.filled_lengths):
                return 0
            return self.filled_lengths[layer_idx]

        def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
            # Behave like DynamicCache for mask construction: callers see only the
            # initialized prefix, not the uninitialized reserved capacity.
            del layer_idx
            return None

        def get_max_length(self) -> int | None:
            return None

        def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
            return self.get_seq_length(layer_idx) + query_length, 0

        def update(
            self,
            key_states: Tensor,
            value_states: Tensor,
            layer_idx: int,
            cache_kwargs: dict[str, Any] | None = None,
        ) -> tuple[Tensor, Tensor]:
            if layer_idx < 0 or key_states.ndim != 4 or value_states.shape != key_states.shape:
                raise ValueError("malformed prefix cache update")
            while len(self.key_cache) <= layer_idx:
                self.key_cache.append(None)
                self.value_cache.append(None)
                self.filled_lengths.append(0)
            current = self.filled_lengths[layer_idx]
            position = None if cache_kwargs is None else cache_kwargs.get("cache_position")
            if position is None:
                position = torch.arange(
                    current,
                    current + key_states.shape[-2],
                    device=key_states.device,
                )
            expected = torch.arange(
                current,
                current + key_states.shape[-2],
                device=position.device,
                dtype=position.dtype,
            )
            if position.shape != expected.shape or not torch.equal(position, expected):
                raise ValueError("prefix cache_position is not the next contiguous slice")
            end = current + key_states.shape[-2]
            if end > self._max_cache_len:
                raise ValueError("prefix cache update exceeds reserved length")
            key, value = self.key_cache[layer_idx], self.value_cache[layer_idx]
            if key is None or value is None:
                shape = (*key_states.shape[:-2], self._max_cache_len, key_states.shape[-1])
                key = torch.empty(shape, dtype=key_states.dtype, device=key_states.device)
                value = torch.empty(shape, dtype=value_states.dtype, device=value_states.device)
                self.key_cache[layer_idx], self.value_cache[layer_idx] = key, value
            elif (
                key.shape[:-2] != key_states.shape[:-2]
                or key.shape[-1] != key_states.shape[-1]
                or key.device != key_states.device
                or value.device != value_states.device
                or key.dtype != key_states.dtype
                or value.dtype != value_states.dtype
            ):
                raise ValueError("prefix cache update structure drifted")
            key.index_copy_(2, position, key_states)
            value.index_copy_(2, position, value_states)
            self.filled_lengths[layer_idx] = end
            return key[:, :, :end], value[:, :, :end]

    return PreallocatedPrefixCache()


def preprocess_image(image: Tensor, tile_size: int = TILE_SIZE) -> Tensor:
    """Torch-only white letterbox→bicubic→ImageNet norm; preserves pixel gradients."""
    if not isinstance(image, Tensor) or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("one image must be a CHW RGB tensor, never a candidate batch")
    if not image.is_floating_point() or min(image.shape[1:]) < 1:
        raise ValueError("image must be nonempty floating-point RGB in [0,1]")
    if not bool(torch.isfinite(image).all()) or not bool(((image >= 0) & (image <= 1)).all()):
        raise ValueError("image must be finite and in [0,1]")
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    value = image.unsqueeze(0).float()
    height, width = image.shape[-2:]
    side = max(height, width)
    left, top = (side - width) // 2, (side - height) // 2
    value = F.pad(value, (left, side - width - left, top, side - height - top), value=1.0)
    value = F.interpolate(
        value, size=(tile_size, tile_size), mode="bicubic", align_corners=False, antialias=True
    ).clamp(0, 1)
    mean = value.new_tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1)
    std = value.new_tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1)
    return (value - mean) / std


def native_chat_formatter(model: nn.Module) -> Callable[[str], str]:
    """Use the pinned model's native template, not another InternVL architecture's."""
    module = importlib.import_module(type(model).__module__)
    get_template = module.get_conv_template

    def format_chat(user_text: str) -> str:
        conv = get_template(model.template)
        conv.system_message = model.system_message
        conv.append_message(conv.roles[0], user_text)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    return format_chat


def _checkpoint_forward(forward: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(forward)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if torch.is_grad_enabled():
            return checkpoint(forward, *args, use_reentrant=False, **kwargs)
        return forward(*args, **kwargs)

    return wrapped


VISION_PREFIX_CHECKPOINT_COUNTS = {
    "vision_prefix_25_language_all": 25,
    "vision_prefix_35_language_all": 35,
}
EVAL_CHECKPOINT_POLICIES = (
    "all",
    "language_only",
    *VISION_PREFIX_CHECKPOINT_COUNTS,
)


def enable_eval_checkpointing(model: nn.Module, *, policy: str = "all") -> int:
    """Checkpoint individual layers without train(), preserving ViT drop-path eval.

    InternVL3.5's vision config has nonzero drop_path_rate. Turning train() on merely
    to activate native gradient checkpointing would make A/B/C inconsistent.
    """
    if policy not in EVAL_CHECKPOINT_POLICIES:
        raise ValueError(f"unsupported eval checkpoint policy: {policy}")
    layer_lists = [model.language_model.model.layers]
    if policy == "all":
        layer_lists.insert(0, model.vision_model.encoder.layers)
    elif policy in VISION_PREFIX_CHECKPOINT_COUNTS:
        vision_layers = model.vision_model.encoder.layers
        if len(vision_layers) != 45:
            raise ValueError("vision-prefix policy requires the pinned 45-layer ViT")
        layer_lists.insert(0, vision_layers[: VISION_PREFIX_CHECKPOINT_COUNTS[policy]])
    count = 0
    for layers in layer_lists:
        for layer in layers:
            if not getattr(layer, "_pointwise_eval_checkpoint", False):
                layer.forward = _checkpoint_forward(layer.forward)
                layer._pointwise_eval_checkpoint = True
                count += 1
    model.eval()
    return count


LANGUAGE_MLP_SEQUENCE_CHUNK_SIZE = 128
LANGUAGE_MLP_SEQUENCE_CHUNK_CONTRACT = "tokenwise-language-mlp-sequence-chunk128-v2"
LANGUAGE_LAYER_ALLOCATOR_TRIM_THRESHOLD_BYTES = 2 * 1024**3
LANGUAGE_LAYER_ALLOCATOR_TRIM_CONTRACT = (
    "low-headroom-synchronized-language-layer-and-cache-update-trim-v3"
)


def _synchronized_empty_cuda_cache(index: int) -> None:
    """Drain device work before returning inactive blocks to the CUDA driver.

    The full-FP32 MI2I scorer repeatedly builds and evicts multi-GiB prefix caches.
    An allocator trim immediately after an asynchronous K/V concat can otherwise
    recycle retired segments while downstream kernels from that layer are still in
    flight on the device.  Synchronizing changes neither tensors nor arithmetic; it
    only makes the allocator-only reclamation boundary explicit and deterministic.
    """
    torch.cuda.synchronize(index)
    with torch.cuda.device(index):
        torch.cuda.empty_cache()


def enable_language_mlp_sequence_chunking(
    model: nn.Module, *, chunk_size: int = LANGUAGE_MLP_SEQUENCE_CHUNK_SIZE
) -> int:
    """Bound Qwen3 MLP activation peaks without changing tokenwise MLP math."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("language MLP sequence chunk size must be a positive integer")
    language_body = getattr(model.language_model, "model", None)
    layers = getattr(language_body, "layers", None)
    if layers is None:
        return 0
    count = 0
    for layer in layers:
        mlp = layer.mlp
        active = getattr(mlp, "_pointwise_sequence_chunk_size", None)
        if active is not None:
            if active != chunk_size:
                raise RuntimeError("language MLP sequence chunk size drift")
            continue
        forward = mlp.forward

        @wraps(forward)
        def chunked_forward(
            hidden_states: Tensor,
            *args: Any,
            _forward: Callable[..., Any] = forward,
            **kwargs: Any,
        ) -> Tensor:
            if hidden_states.ndim < 2 or hidden_states.shape[-2] <= chunk_size:
                return _forward(hidden_states, *args, **kwargs)
            outputs = [
                _forward(part, *args, **kwargs)
                for part in hidden_states.split(chunk_size, dim=-2)
            ]
            if not outputs or any(not isinstance(value, Tensor) for value in outputs):
                raise TypeError("pinned language MLP must return one tensor")
            return torch.cat(outputs, dim=-2)

        mlp.forward = chunked_forward
        mlp._pointwise_sequence_chunk_size = chunk_size
        count += 1
    model._pointwise_language_mlp_sequence_chunk_size = chunk_size
    return count


def enable_language_layer_allocator_trimming(
    model: nn.Module,
    *,
    threshold_bytes: int = LANGUAGE_LAYER_ALLOCATOR_TRIM_THRESHOLD_BYTES,
) -> int:
    """Release only inactive CUDA reserve before a low-headroom decoder layer.

    DynamicCache concatenation retires one shorter K/V tensor per preceding layer.
    On the 38B FP32 scorer those dead blocks can remain fragmented until the end of
    a 512-token prefix block, even though the next SDPA allocation is only 16 MiB.
    The wrapper changes no live tensor and becomes a no-op while driver-visible free
    memory remains above the explicit threshold.
    """
    if type(threshold_bytes) is not int or threshold_bytes < 1:
        raise ValueError("language allocator trim threshold must be a positive integer")
    language_body = getattr(model.language_model, "model", None)
    layers = getattr(language_body, "layers", None)
    if layers is None:
        return 0
    count = 0
    for layer in layers:
        active = getattr(layer, "_pointwise_allocator_trim_threshold_bytes", None)
        if active is not None:
            if active != threshold_bytes:
                raise RuntimeError("language allocator trim threshold drift")
            continue
        indices = tuple(
            sorted(
                {
                    parameter.device.index
                    for parameter in layer.parameters()
                    if parameter.device.type == "cuda"
                    and parameter.device.index is not None
                }
            )
        )
        forward = layer.forward

        @wraps(forward)
        def trimmed_forward(
            *args: Any,
            _forward: Callable[..., Any] = forward,
            _indices: tuple[int, ...] = indices,
            **kwargs: Any,
        ) -> Any:
            if torch.cuda.is_available():
                for index in _indices:
                    free, _total = torch.cuda.mem_get_info(index)
                    if free >= threshold_bytes:
                        continue
                    _synchronized_empty_cuda_cache(index)
            return _forward(*args, **kwargs)

        layer.forward = trimmed_forward
        layer._pointwise_allocator_trim_threshold_bytes = threshold_bytes
        count += 1
    model._pointwise_language_layer_allocator_trim_threshold_bytes = threshold_bytes
    return count


def enable_cache_update_allocator_trimming(
    cache: Any,
    *,
    threshold_bytes: int = LANGUAGE_LAYER_ALLOCATOR_TRIM_THRESHOLD_BYTES,
) -> bool:
    """Release retired DynamicCache K/V storage immediately after each concat.

    A layer-level pre-forward trim cannot reclaim the old K/V tensors retired by
    that same layer's ``DynamicCache.update``.  On a long prefix, native SDPA runs
    immediately after the concat and can therefore OOM despite hundreds of MiB of
    now-inactive reserve.  This wrapper keeps the native cache update and returned
    tensors unchanged, then trims only inactive allocator blocks before SDPA.
    """
    if type(threshold_bytes) is not int or threshold_bytes < 1:
        raise ValueError("cache allocator trim threshold must be a positive integer")
    active = getattr(cache, "_pointwise_allocator_trim_threshold_bytes", None)
    if active is not None:
        if active != threshold_bytes:
            raise RuntimeError("cache allocator trim threshold drift")
        return False
    update = getattr(cache, "update", None)
    if not callable(update):
        raise TypeError("prefix cache does not expose a callable update")

    @wraps(update)
    def trimmed_update(*args: Any, **kwargs: Any) -> Any:
        result = update(*args, **kwargs)
        if not (
            isinstance(result, (tuple, list))
            and len(result) == 2
            and all(isinstance(value, Tensor) for value in result)
        ):
            raise TypeError("prefix cache update must return key/value tensors")
        indices = tuple(
            sorted(
                {
                    value.device.index
                    for value in result
                    if value.device.type == "cuda" and value.device.index is not None
                }
            )
        )
        if torch.cuda.is_available():
            for index in indices:
                free, _total = torch.cuda.mem_get_info(index)
                if free >= threshold_bytes:
                    continue
                _synchronized_empty_cuda_cache(index)
        return result

    cache.update = trimmed_update
    cache._pointwise_allocator_trim_threshold_bytes = threshold_bytes
    return True



PREFIX_KV_CACHE_BUILD_CHUNK_SIZE = 64
PREFIX_KV_CACHE_BUILD_CHUNK_CONTRACT = (
    "causal-prefix-cache-build-chunk64-preallocated-zero-copy-v11"
)
DEVICE_MAP_CONTRACT = "vision-projector0-headcpu-decoder26-38-v6"


def two_gpu_device_map(config: Any, devices: Sequence[int] = (0, 1)) -> dict[str, int]:
    """Balance frozen vision/projector and contiguous Qwen3 layers over two GPUs."""
    if len(devices) != 2 or devices[0] == devices[1] or min(devices) < 0:
        raise ValueError("exactly two distinct CUDA devices are required")
    if config.llm_config.architectures != ["Qwen3ForCausalLM"]:
        raise ValueError("expected pinned InternVL3.5-38B Qwen3 architecture")
    count = int(config.llm_config.num_hidden_layers)
    # GPU0 also owns the ~6B vision stack and token embeddings. The old
    # full-prefix forward needed 25/39 to avoid a GPU0 activation peak, but the
    # incremental/chunked path has removed that peak. Use the balanced 26/38 split;
    # the smaller projector relocation below corrects the remaining GPU1 skew.
    first_count = max(1, int(count * 26 / 64))
    # The full-vocabulary head is loaded on GPU1, then moved intact to CPU for its
    # one-token FP32 projection. Restore the balanced 26/38 decoder split after that
    # move. The 350 MiB projector belongs on GPU0 now: repeated long-prefix traces
    # leave GPU0 multiple GiB free while GPU1 reaches the final 20--62 MiB allocation.
    result = {"vision_model": devices[0], "mlp1": devices[0]}
    result.update(
        {
            "language_model.model.embed_tokens": devices[0],
            "language_model.model.norm": devices[0],
            "language_model.model.rotary_emb": devices[0],
            "language_model.lm_head": devices[1],
        }
    )
    result.update(
        {
            f"language_model.model.layers.{index}": devices[0 if index < first_count else 1]
            for index in range(count)
        }
    )
    return result


class InternVLPointwiseScorer:
    """Frozen independent scorer; gradients flow only through the sole target image."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        chat_formatter: Callable[[str], str] | None = None,
        tile_size: int = TILE_SIZE,
        max_context_tokens: int = 8192,
        min_score_token_mass: float = 0.0,
        artifact_metadata: dict[str, Any] | None = None,
        compute_dtype: ComputeDtype | None = None,
        enable_prefix_kv_cache: bool = False,
        eval_checkpoint_policy: str = "explicit_injection_unattested",
        eval_checkpoint_counts: dict[str, int] | None = None,
        rubric_text: str = RUBRIC,
    ) -> None:
        if not 0 <= min_score_token_mass <= 1:
            raise ValueError("min_score_token_mass must lie in [0,1]")
        self.model = model.eval().requires_grad_(False)
        if not isinstance(rubric_text, str) or not rubric_text.strip():
            raise ValueError("pointwise reward rubric must be nonempty text")
        self.rubric_text = rubric_text
        self.rubric_sha256 = rubric_sha256(rubric_text)
        self.protocol_sha256 = protocol_sha256(rubric_text)
        self.requested_compute_dtype = compute_dtype
        if enable_prefix_kv_cache and compute_dtype not in {
            "float32",
            "float16_vision_fp32_llm_head",
        }:
            raise ValueError("causal prefix KV cache requires an FP32 language scorer")
        self.enable_prefix_kv_cache = enable_prefix_kv_cache
        if eval_checkpoint_policy not in {
            *EVAL_CHECKPOINT_POLICIES,
            "disabled",
            "explicit_injection_unattested",
        }:
            raise ValueError("invalid eval checkpoint policy attestation")
        self.eval_checkpoint_policy = eval_checkpoint_policy
        self.eval_checkpoint_counts = dict(
            eval_checkpoint_counts or {"vision": 0, "language": 0}
        )
        if set(self.eval_checkpoint_counts) != {"vision", "language"} or any(
            type(value) is not int or value < 0
            for value in self.eval_checkpoint_counts.values()
        ):
            raise ValueError("invalid eval checkpoint layer counts")
        # Per-forward observations must not cross-contaminate concurrent chunk lanes.
        self._thread_state = threading.local()
        self.language_mlp_sequence_chunk_size = int(
            getattr(model, "_pointwise_language_mlp_sequence_chunk_size", 0)
        )
        self.language_layer_allocator_trim_threshold_bytes = int(
            getattr(
                model,
                "_pointwise_language_layer_allocator_trim_threshold_bytes",
                0,
            )
        )
        if compute_dtype is not None:
            expected_dtype = _configure_compute_dtype(compute_dtype)
            has_parameters = any(True for _ in model.parameters())
            if compute_dtype in {
                "bfloat16_fp32_head", "float16_fp32_head",
                "float16_llm_fp32_vision_head",
            } and has_parameters:
                enable_fp32_lm_head(model)
            body = [
                p
                for name, p in model.named_parameters()
                if not name.startswith("language_model.lm_head.")
            ]
            if compute_dtype == "float16_llm_fp32_vision_head" and has_parameters:
                if not getattr(model.mlp1, "_pointwise_fp16_bridge", False):
                    raise ValueError("split precision visual bridge is not installed")
                groups = {
                    "vision": list(model.vision_model.parameters()),
                    "projector": list(model.mlp1.parameters()),
                    "language_body": [
                        p for name, p in model.language_model.named_parameters()
                        if not name.startswith("lm_head.")
                    ],
                    "head": list(model.language_model.lm_head.parameters()),
                }
                expected = {
                    "vision": torch.float32, "projector": torch.float16,
                    "language_body": torch.float16, "head": torch.float32,
                }
                if any(
                    not values or any(
                        p.dtype != expected[name] for p in values if p.is_floating_point()
                    ) for name, values in groups.items()
                ):
                    raise ValueError("loaded split-precision parameter dtype differs")
            elif compute_dtype == "float16_vision_fp32_llm_head" and has_parameters:
                if not getattr(model.mlp1, "_pointwise_fp32_bridge", False):
                    raise ValueError("vision-FP16 visual bridge is not installed")
                groups = {
                    "vision": list(model.vision_model.parameters()),
                    "projector": list(model.mlp1.parameters()),
                    "language_body": [
                        p
                        for name, p in model.language_model.named_parameters()
                        if not name.startswith("lm_head.")
                    ],
                    "head": list(model.language_model.lm_head.parameters()),
                }
                expected = {
                    "vision": torch.float16,
                    "projector": torch.float32,
                    "language_body": torch.float32,
                    "head": torch.float32,
                }
                if any(
                    not values
                    or any(
                        p.dtype != expected[name]
                        for p in values
                        if p.is_floating_point()
                    )
                    for name, values in groups.items()
                ):
                    raise ValueError("loaded vision-FP16 parameter dtype differs")
            else:
                parameters = (
                    body
                    if compute_dtype in {"bfloat16_fp32_head", "float16_fp32_head"}
                    else list(model.parameters())
                )
                if any(p.dtype != expected_dtype for p in parameters if p.is_floating_point()):
                    raise ValueError("loaded floating parameter dtype differs from compute_dtype")
        self.tokenizer = tokenizer
        self.chat_formatter = chat_formatter or native_chat_formatter(model)
        self.tile_size = tile_size
        self.max_context_tokens = max_context_tokens
        self.min_score_token_mass = min_score_token_mass
        self.artifact_metadata = artifact_metadata or {"model_source_kind": "explicit-injection"}
        self._implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        # Static condition images never receive gradients. Cache only their detached
        # visual tokens; targets are always recomputed so every returned image
        # gradient remains bound to the current candidate tensor.
        self._condition_feature_cache: OrderedDict[str, tuple[Tensor, ...]] = OrderedDict()
        # Formal training walks unique conditions.  Retaining features from older
        # conditions therefore has no hit-rate benefit and consumes the small GPU0
        # headroom left by the full-FP32 38B scorer.
        self._condition_feature_cache_limit = 1
        self._prefix_kv_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._prefix_kv_cache_limit = 1
        self._cache_lock = threading.RLock()
        self._allocator_recovery_lock = threading.Lock()
        self._static_activation_oom_retry_count = 0
        self._target_activation_oom_retry_count = 0
        self._language_activation_oom_retry_count = 0
        self._cuda_device_indices = tuple(sorted({
            int(parameter.device.index)
            for parameter in self.model.parameters()
            if parameter.device.type == "cuda" and parameter.device.index is not None
        }))
        self.num_image_token = int(model.num_image_token)
        self.image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        if self.image_token_id is None or self.image_token_id == tokenizer.unk_token_id:
            raise ValueError("tokenizer has no dedicated IMG_CONTEXT token")
        self.model.img_context_token_id = self.image_token_id
        self.score_token_ids = []
        for score in range(1, 6):
            ids = tokenizer.encode(str(score), add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids) != str(score):
                raise ValueError(f"score {score} must be exactly one round-tripping token")
            self.score_token_ids.append(ids[0])
        if len(set(self.score_token_ids)) != 5:
            raise ValueError("rating digits must have distinct token IDs")
        self._tokenizer_sha256 = (
            _sha(json.dumps(tokenizer.get_vocab(), sort_keys=True))
            if hasattr(tokenizer, "get_vocab")
            else None
        )

    @classmethod
    def preflight(
        cls,
        *,
        snapshot_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        devices: Sequence[int] = (0, 1),
        local_files_only: bool = True,
        max_context_tokens: int = 8192,
        compute_dtype: ComputeDtype = "bfloat16",
        enable_prefix_kv_cache: bool = False,
        checkpoint_policy: str = "all",
        rubric_text: str = RUBRIC,
    ) -> dict[str, Any]:
        """Import actual pinned native code/tokenizer and validate slots without weights."""
        _configure_compute_dtype(compute_dtype)
        if checkpoint_policy not in EVAL_CHECKPOINT_POLICIES:
            raise ValueError(f"unsupported eval checkpoint policy: {checkpoint_policy}")
        import transformers
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        source = MODEL_ID if snapshot_dir is None else str(Path(snapshot_dir).resolve())
        if snapshot_dir is not None and not Path(source).name.endswith(MODEL_REVISION):
            raise ValueError("local snapshot must identify pinned model revision")
        options = {
            "revision": MODEL_REVISION,
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
            "local_files_only": local_files_only,
        }
        config = AutoConfig.from_pretrained(source, trust_remote_code=True, **options)
        model_class = get_class_from_dynamic_module(config.auto_map["AutoModel"], source, **options)
        module = importlib.import_module(model_class.__module__)
        tokenizer = AutoTokenizer.from_pretrained(
            source, trust_remote_code=True, use_fast=False, **options
        )
        device_map = two_gpu_device_map(config, devices)
        image_size = config.force_image_size or config.vision_config.image_size
        # An empty structural holder is deliberate: never instantiate a 38B model here.
        holder = nn.Module()
        holder.num_image_token = int(
            (image_size // config.vision_config.patch_size) ** 2 * config.downsample_ratio**2
        )

        def format_chat(body: str) -> str:
            conv = module.get_conv_template(config.template)
            conv.append_message(conv.roles[0], body)
            conv.append_message(conv.roles[1], None)
            return conv.get_prompt()

        structural = cls(
            holder,
            tokenizer,
            chat_formatter=format_chat,
            max_context_tokens=max_context_tokens,
            compute_dtype=compute_dtype,
            enable_prefix_kv_cache=enable_prefix_kv_cache,
            eval_checkpoint_policy=checkpoint_policy,
            eval_checkpoint_counts={"vision": 0, "language": 0},
            rubric_text=rubric_text,
        )
        roles_checked = []
        image = torch.zeros(3, 1, 1)
        for count in (0, 1, 2, 4, 10):
            condition = PointwiseCondition(
                "Preserve every reference role and follow the edit instruction.",
                image,
                (image,) * count,
                tuple(f"Reference role {i}" for i in range(1, count + 1)),
            )
            _, roles, _, ids = structural._prepare(condition, image)
            roles_checked.append(
                {
                    "reference_count": count,
                    "roles": roles,
                    "tokens": len(ids),
                    "score_position": len(ids) - 1,
                }
            )
        return {
            "status": "PASS_CPU_PREFLIGHT",
            "weights_loaded": False,
            "requested_compute_dtype": compute_dtype,
            "weight_dtype": "unloaded",
            "body_weight_dtype": "unloaded",
            "head_weight_dtype": "unloaded",
            "logits_dtype": "unloaded",
            "score_compute_dtype": "torch.float32",
            "precision_contract": structural.attestation()["precision_contract"],
            "causal_prefix_kv_cache_enabled": enable_prefix_kv_cache,
            "causal_prefix_kv_cache_contract": structural.attestation()[
                "causal_prefix_kv_cache_contract"
            ],
            "prefix_kv_cache_build_chunk_size": structural.attestation()[
                "prefix_kv_cache_build_chunk_size"
            ],
            "prefix_kv_cache_build_chunk_contract": structural.attestation()[
                "prefix_kv_cache_build_chunk_contract"
            ],
            "eval_checkpoint_policy": checkpoint_policy,
            "eval_checkpoint_weights_loaded": False,
            **_precision_state(),
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_source": source,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "model_class": model_class.__name__,
            "score_token_ids": structural.score_token_ids,
            "image_token_id": structural.image_token_id,
            "num_image_token": holder.num_image_token,
            "tokenizer_sha256": structural._tokenizer_sha256,
            "role_checks": roles_checked,
            "device_map": device_map,
            "rubric_sha256": structural.rubric_sha256,
            "protocol_sha256": structural.protocol_sha256,
        }

    @classmethod
    def from_pretrained(
        cls,
        *,
        devices: Sequence[int] = (0, 1),
        cache_dir: str | Path | None = None,
        gradient_checkpointing: bool = True,
        local_files_only: bool = True,
        snapshot_dir: str | Path | None = None,
        compute_dtype: ComputeDtype = "bfloat16",
        checkpoint_policy: str = "all",
        **kwargs: Any,
    ) -> InternVLPointwiseScorer:
        """Load only official pinned 38B weights; no internal 26B checkpoint fallback."""
        dtype = _configure_compute_dtype(compute_dtype)
        if checkpoint_policy not in EVAL_CHECKPOINT_POLICIES:
            raise ValueError(f"unsupported eval checkpoint policy: {checkpoint_policy}")
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        options = {
            "revision": MODEL_REVISION,
            "trust_remote_code": True,
            "local_files_only": local_files_only,
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
        }
        source = MODEL_ID
        artifact_metadata: dict[str, Any] = {"model_source_kind": "pinned-hub-revision"}
        if snapshot_dir is not None:
            snapshot = Path(snapshot_dir).resolve()
            if not snapshot.name.endswith(MODEL_REVISION):
                raise ValueError(
                    "local snapshot directory must explicitly identify the pinned revision"
                )
            config_file = snapshot / "config.json"
            index_file = snapshot / "model.safetensors.index.json"
            index = json.loads(index_file.read_text())
            shards = set(index["weight_map"].values())
            if not shards or any(
                Path(name).name != name or not (snapshot / name).is_file() for name in shards
            ):
                raise ValueError("pinned local snapshot has missing or unsafe weight shards")
            source = str(snapshot)
            artifact_metadata = {
                "model_source_kind": "pinned-local-snapshot",
                "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
                "weights_index_sha256": hashlib.sha256(index_file.read_bytes()).hexdigest(),
                "weight_shard_count": len(shards),
            }
        config = AutoConfig.from_pretrained(source, **options)
        if config.architectures != ["InternVLChatModel"]:
            raise ValueError("wrong pinned model architecture")
        device_map = two_gpu_device_map(config, devices)
        artifact_metadata.update(
            {
                "device_map_contract": DEVICE_MAP_CONTRACT,
                "device_map_sha256": _sha(json.dumps(device_map, sort_keys=True)),
            }
        )
        model = AutoModel.from_pretrained(
            source,
            config=config,
            torch_dtype=dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            **options,
        )
        if compute_dtype == "float32" and kwargs.get("enable_prefix_kv_cache") is True:
            enable_cpu_fp32_lm_head(model)
            gc.collect()
            if torch.cuda.is_available():
                _synchronized_empty_cuda_cache(int(devices[1]))
        # SDPA avoids eager full attention matrices and supports image backward.
        model.language_model.config._attn_implementation = "sdpa"
        language_body = getattr(model.language_model, "model", None)
        language_layers = getattr(language_body, "layers", None)
        chunked_mlp_layers = enable_language_mlp_sequence_chunking(model)
        if language_layers is not None and chunked_mlp_layers != len(language_layers):
            raise RuntimeError("failed to chunk every pinned language MLP")
        # The formal full-FP32 prefix-cache path already moves the 2.9 GiB head to
        # CPU.  Repeated device synchronizations inside every decoder layer and
        # DynamicCache update then provide no required headroom and have repeatedly
        # surfaced a stale asynchronous illegal-address at the synchronization
        # boundary.  Keep only the block/target low-headroom reclamation points.
        if compute_dtype == "float32" and kwargs.get("enable_prefix_kv_cache") is True:
            model._pointwise_language_layer_allocator_trim_threshold_bytes = 0
            trimmed_language_layers = 0
        else:
            trimmed_language_layers = enable_language_layer_allocator_trimming(model)
            if language_layers is not None and trimmed_language_layers != len(language_layers):
                raise RuntimeError("failed to install every language allocator trim")
        if compute_dtype == "float16_llm_fp32_vision_head":
            model.vision_model.float()
            enable_fp16_visual_projector_bridge(model)
        elif compute_dtype == "float16_vision_fp32_llm_head":
            model.vision_model.half()
            enable_fp32_visual_projector_bridge(model)
        if gradient_checkpointing:
            enable_eval_checkpointing(model, policy=checkpoint_policy)
            effective_checkpoint_policy = checkpoint_policy
            checkpoint_counts = {
                "vision": sum(
                    bool(getattr(layer, "_pointwise_eval_checkpoint", False))
                    for layer in model.vision_model.encoder.layers
                ),
                "language": sum(
                    bool(getattr(layer, "_pointwise_eval_checkpoint", False))
                    for layer in model.language_model.model.layers
                ),
            }
        else:
            effective_checkpoint_policy = "disabled"
            checkpoint_counts = {"vision": 0, "language": 0}
        tokenizer = AutoTokenizer.from_pretrained(source, use_fast=False, **options)
        return cls(
            model,
            tokenizer,
            artifact_metadata=artifact_metadata,
            compute_dtype=compute_dtype,
            eval_checkpoint_policy=effective_checkpoint_policy,
            eval_checkpoint_counts=checkpoint_counts,
            **kwargs,
        )

    def attestation(self) -> dict[str, Any]:
        weight_dtypes = sorted(
            {str(p.dtype) for p in self.model.parameters() if p.is_floating_point()}
        )
        named = list(self.model.named_parameters())
        body_dtype = _dtype_summary(
            [p for name, p in named if not name.startswith("language_model.lm_head.")]
        )
        head_dtype = _dtype_summary(
            [p for name, p in named if name.startswith("language_model.lm_head.")]
        )
        head = getattr(getattr(self.model, "language_model", None), "lm_head", None)
        head_device = (
            str(next(head.parameters()).device)
            if head is not None and any(True for _ in head.parameters())
            else "unloaded"
        )
        vision_dtype = (
            _dtype_summary(list(self.model.vision_model.parameters()))
            if hasattr(self.model, "vision_model")
            else "unloaded"
        )
        projector_dtype = (
            _dtype_summary(list(self.model.mlp1.parameters()))
            if hasattr(self.model, "mlp1")
            else "unloaded"
        )
        language_body_dtype = (
            _dtype_summary(
                [
                    p
                    for name, p in self.model.language_model.named_parameters()
                    if not name.startswith("lm_head.")
                ]
            )
            if hasattr(self.model, "language_model")
            else "unloaded"
        )
        mixed = self.requested_compute_dtype in {
            "bfloat16_fp32_head", "float16_fp32_head", "float16_llm_fp32_vision_head"
        }
        fp16_mixed = self.requested_compute_dtype == "float16_fp32_head"
        split_fp16 = self.requested_compute_dtype == "float16_llm_fp32_vision_head"
        vision_fp16 = self.requested_compute_dtype == "float16_vision_fp32_llm_head"
        tf32 = self.requested_compute_dtype == "float32_tf32"
        processor = {
            "name": "torch-white-letterbox-bicubic-imagenet-v1",
            "tile_size": self.tile_size,
            "patches_per_independent_image": 1,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }
        return {
            **self.artifact_metadata,
            "requested_compute_dtype": self.requested_compute_dtype,
            "weight_dtype": (
                weight_dtypes[0]
                if len(weight_dtypes) == 1
                else "mixed"
                if weight_dtypes
                else "unloaded"
            ),
            "floating_parameter_dtypes": weight_dtypes,
            "body_weight_dtype": body_dtype,
            "head_weight_dtype": head_dtype,
            "head_execution_device": head_device,
            "head_execution_contract": (
                CPU_FP32_HEAD_CONTRACT
                if getattr(self.model, "_pointwise_cpu_fp32_head", False)
                else "native"
            ),
            "vision_weight_dtype": vision_dtype,
            "projector_weight_dtype": projector_dtype,
            "language_body_weight_dtype": language_body_dtype,
            "vision_output_dtype_expected": (
                "torch.float16"
                if vision_fp16
                else "torch.float32"
                if split_fp16
                else vision_dtype
            ),
            "visual_bridge_output_dtype_expected": (
                "torch.float32"
                if vision_fp16
                else "torch.float16"
                if split_fp16
                else None
            ),
            "vision_output_dtype_observed": getattr(
                self._thread_state, "vision_output_dtype", None
            ),
            "visual_bridge_output_dtype_observed": getattr(
                self._thread_state, "visual_bridge_output_dtype", None
            ),
            "logits_dtype": "torch.float32" if mixed else head_dtype,
            "logits_dtype_observed": getattr(self._thread_state, "logits_dtype", None),
            "score_compute_dtype": "torch.float32",
            "precision_contract": (
                VISION_FP16_PRECISION_CONTRACT if vision_fp16
                else SPLIT_FP16_PRECISION_CONTRACT if split_fp16
                else FP16_MIXED_PRECISION_CONTRACT if fp16_mixed
                else MIXED_PRECISION_CONTRACT if mixed else TF32_PRECISION_CONTRACT if tf32
                else "uniform-" + str(self.requested_compute_dtype) + "-v1"
            ),
            **_precision_state(),
            "schema_version": 1,
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "rubric_sha256": self.rubric_sha256,
            "protocol_sha256": self.protocol_sha256,
            "processor_sha256": _sha(json.dumps(processor, sort_keys=True)),
            "implementation_sha256": self._implementation_sha256,
            "tokenizer_sha256": self._tokenizer_sha256,
            "score_prefix": SCORE_PREFIX,
            "score_scale": [1, 5],
            "tile_size": self.tile_size,
            "preprocess": processor["name"],
            "candidates_per_request": 1,
            "max_candidates_per_request": 6,
            "condition_feature_cache": "detached-active-condition1-sha256-v1",
            "target_activation_allocator_contract": (
                "static-and-target-single-oom-retry-v3"
            ),
            "language_activation_allocator_contract": (
                "language-forward-single-oom-retry-after-unwind-v1"
            ),
            "language_mlp_sequence_chunk_size": self.language_mlp_sequence_chunk_size,
            "language_mlp_sequence_chunk_contract": (
                LANGUAGE_MLP_SEQUENCE_CHUNK_CONTRACT
                if self.language_mlp_sequence_chunk_size
                else "disabled"
            ),
            "language_layer_allocator_trim_threshold_bytes": (
                self.language_layer_allocator_trim_threshold_bytes
            ),
            "language_layer_allocator_trim_contract": (
                LANGUAGE_LAYER_ALLOCATOR_TRIM_CONTRACT
                if self.language_layer_allocator_trim_threshold_bytes
                else "disabled"
            ),
            "static_activation_oom_retry_count": self._static_activation_oom_retry_count,
            "target_activation_oom_retry_count": self._target_activation_oom_retry_count,
            "language_activation_oom_retry_count": self._language_activation_oom_retry_count,
            "causal_prefix_kv_cache_enabled": self.enable_prefix_kv_cache,
            "causal_prefix_kv_cache_contract": (
                PREFIX_KV_CACHE_CONTRACT if self.enable_prefix_kv_cache else "disabled"
            ),
            "causal_prefix_kv_cache_max_conditions": self._prefix_kv_cache_limit,
            "prefix_kv_cache_build_chunk_size": (
                PREFIX_KV_CACHE_BUILD_CHUNK_SIZE if self.enable_prefix_kv_cache else 0
            ),
            "prefix_kv_cache_build_chunk_contract": (
                PREFIX_KV_CACHE_BUILD_CHUNK_CONTRACT
                if self.enable_prefix_kv_cache
                else "disabled"
            ),
            "eval_checkpoint_policy": self.eval_checkpoint_policy,
            "eval_checkpoint_vision_layers": self.eval_checkpoint_counts["vision"],
            "eval_checkpoint_language_layers": self.eval_checkpoint_counts["language"],
            "max_context_tokens": self.max_context_tokens,
            "min_score_token_mass": self.min_score_token_mass,
            "model_training": self.model.training,
            "model_parameters_frozen": all(not p.requires_grad for p in self.model.parameters()),
        }

    def _prepare(
        self, condition: PointwiseCondition, target: Tensor
    ) -> tuple[list[Tensor], list[str], str, list[int]]:
        condition.validate()
        images, roles, descriptions = [], [], []
        if condition.source is not None:
            images.append(condition.source.detach())
            roles.append("SOURCE")
            descriptions.append("Original image to edit.")
        for index, (image, description) in enumerate(
            zip(condition.references, condition.reference_roles, strict=True), start=1
        ):
            images.append(image.detach())
            roles.append(f"REF_{index}")
            descriptions.append(description)
        images.append(target)
        roles.append("TARGET")
        descriptions.append("The sole generated image being evaluated.")
        visual = "<img>" + IMAGE_TOKEN * self.num_image_token + "</img>"
        body = self.rubric_text + "\nTask instruction (JSON string): " + json.dumps(
            condition.instruction
        )
        for role, description in zip(roles, descriptions, strict=True):
            body += f"\n{role} role={json.dumps(description)}:\n{visual}\n"
        prompt = self.chat_formatter(body) + SCORE_PREFIX
        ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if len(ids) > self.max_context_tokens:
            raise ValueError(
                "context budget exceeded; refusing to truncate instruction/image roles"
            )
        # Verify the position structurally, not by searching all text for a digit.
        for score, token in zip(range(1, 6), self.score_token_ids, strict=True):
            appended = self.tokenizer.encode(prompt + str(score), add_special_tokens=True)
            if appended != [*ids, token]:
                raise ValueError("score prefix boundary changes tokenization; read position unsafe")
        expected = len(images) * self.num_image_token
        if ids.count(self.image_token_id) != expected:
            raise ValueError("image token/role count mismatch")
        return images, roles, prompt, ids

    @staticmethod
    def _condition_cache_key(condition: PointwiseCondition) -> str:
        digest = hashlib.sha256()
        digest.update(condition.instruction.encode())
        digest.update(json.dumps(condition.reference_roles).encode())
        for image in (() if condition.source is None else (condition.source,)) + condition.references:
            value = image.detach().float().cpu().contiguous()
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    def _static_features(self, condition: PointwiseCondition) -> tuple[Tensor, ...]:
        key = self._condition_cache_key(condition)
        with self._cache_lock:
            cached = self._condition_feature_cache.get(key)
            if cached is not None:
                return cached
        vision_parameter = next(self.model.vision_model.parameters())
        images = (() if condition.source is None else (condition.source,)) + condition.references
        features = []
        with torch.no_grad():
            for image in images:
                pixels = preprocess_image(image.detach(), self.tile_size).to(
                    device=vision_parameter.device, dtype=vision_parameter.dtype
                )
                feature = self._extract_static_features(pixels)
                if feature.shape[:2] != (1, self.num_image_token):
                    raise ValueError("one condition image has unexpected visual tokens")
                features.append(feature.detach())
        result = tuple(features)
        with self._cache_lock:
            cached = self._condition_feature_cache.get(key)
            if cached is not None:
                return cached
            self._condition_feature_cache[key] = result
            while len(self._condition_feature_cache) > self._condition_feature_cache_limit:
                self._condition_feature_cache.popitem(last=False)
        return result

    def _activate_condition_caches(self, condition: PointwiseCondition) -> str:
        """Drop the previous condition before allocating the next target activations.

        Prefix eviction used to happen inside ``_cached_language_logits``, after
        target ViT features and input embeddings were already allocated.  A long
        next prompt could therefore overlap its activations with the prior prompt's
        large K/V cache and OOM despite the nominal LRU-one contract.
        """
        key = self._condition_cache_key(condition)
        released = False
        with self._cache_lock:
            for cache in (self._prefix_kv_cache, self._condition_feature_cache):
                stale = [value for value in cache if value != key]
                for value in stale:
                    del cache[value]
                released = released or bool(stale)
        if released:
            # Make the just-evicted blocks available before the next target ViT
            # allocation.  This runs once per condition, never once per K=6 chunk.
            for index in self._cuda_device_indices:
                _synchronized_empty_cuda_cache(index)
        return key

    def _trim_cuda_allocator_before_target(self) -> None:
        """Return fragmented reserve before the target ViT needs its peak block.

        The full-FP32 38B scorer leaves very little driver-visible headroom.  Even
        with one active condition and candidate microbatch one, long formal runs
        can leave hundreds of MiB reserved in blocks that cannot satisfy the
        ViT's next contiguous allocation.  Emptying only on condition eviction is
        too early: prompt embedding allocation can fragment the reserve again.
        This late, low-headroom trim changes neither tensors nor model state.
        """
        if not torch.cuda.is_available():
            return
        minimum_free = 2 * 1024**3
        for index in self._cuda_device_indices:
            free, _total = torch.cuda.mem_get_info(index)
            if free >= minimum_free:
                continue
            _synchronized_empty_cuda_cache(index)

    def _extract_vision_features_with_retry(self, pixels: Tensor, *, kind: str) -> Tensor:
        """Retry one frozen ViT forward after allocator-only recovery.

        Source/reference and target images execute the same frozen vision tower.
        Either can hit the final contiguous-allocation boundary after a long FP32
        run, so both must receive the same one-retry fail-closed contract. The
        first OOM unwinds before unused reserve is returned; the retry uses the
        identical pixels and model. A second OOM propagates.
        """
        if kind not in {"static", "target"}:
            raise ValueError("vision allocator retry kind must be static or target")
        try:
            return self.model.extract_feature(pixels)
        except torch.cuda.OutOfMemoryError:
            pass
        with self._allocator_recovery_lock:
            gc.collect()
            for index in self._cuda_device_indices:
                _synchronized_empty_cuda_cache(index)
            counter = f"_{kind}_activation_oom_retry_count"
            setattr(self, counter, getattr(self, counter) + 1)
            return self.model.extract_feature(pixels)

    def _extract_static_features(self, pixels: Tensor) -> Tensor:
        return self._extract_vision_features_with_retry(pixels, kind="static")

    def _extract_target_features(self, pixels: Tensor) -> Tensor:
        return self._extract_vision_features_with_retry(pixels, kind="target")

    def prefix_cache_ready(self, condition: PointwiseCondition, batch_size: int) -> bool:
        if not self.enable_prefix_kv_cache or batch_size < 1:
            return False
        key = self._condition_cache_key(condition)
        with self._cache_lock:
            condition_entry = self._prefix_kv_cache.get(key)
            return bool(
                condition_entry is not None
                and batch_size in condition_entry["batch_variants"]
            )

    def prepare_prefix_cache(
        self, condition: PointwiseCondition, targets: Sequence[Tensor]
    ) -> None:
        """Serially materialize one immutable batch variant before parallel suffixes."""
        if not self.enable_prefix_kv_cache or not targets:
            raise ValueError("prefix cache preparation requires enabled cache and targets")
        if self.prefix_cache_ready(condition, len(targets)):
            # The static feature cache must also be populated before worker reads.
            self._static_features(condition)
            return
        with torch.no_grad():
            self.score_batch([condition] * len(targets), targets, mode="expectation")
        if not self.prefix_cache_ready(condition, len(targets)):
            raise RuntimeError("prefix cache preparation did not materialize requested batch")

    @staticmethod
    def _cache_storage_fingerprint(
        layers: tuple[tuple[Tensor, Tensor], ...]
    ) -> tuple[tuple[Any, ...], ...]:
        return tuple(
            (
                key.data_ptr(), key._version, tuple(key.shape), str(key.dtype), str(key.device),
                value.data_ptr(), value._version, tuple(value.shape),
                str(value.dtype), str(value.device),
            )
            for key, value in layers
        )

    def _target_slot_identity(
        self,
        condition: PointwiseCondition,
        prompt: str,
        ids: list[int],
        positions: Tensor,
        batch_size: int,
    ) -> dict[str, Any]:
        target = positions[-self.num_image_token :]
        if target.numel() != self.num_image_token:
            raise ValueError("prompt has no complete final TARGET image slot")
        start = int(target[0])
        expected = torch.arange(start, start + self.num_image_token, device=target.device)
        if not torch.equal(target, expected) or int(target[-1]) >= len(ids):
            raise ValueError("TARGET IMG_CONTEXT tokens are not one final contiguous image slot")
        if positions.numel() > self.num_image_token and bool(
            (positions[: -self.num_image_token] >= start).any()
        ):
            raise ValueError("a condition image slot appears after TARGET")
        identity = {
            "condition_sha256": self._condition_cache_key(condition),
            "prompt_sha256": _sha(prompt),
            "input_ids_sha256": _sha(json.dumps(ids, separators=(",", ":"))),
            "prefix_token_ids_sha256": _sha(
                json.dumps(ids[:start], separators=(",", ":"))
            ),
            "batch_size": batch_size,
            "prefix_length": start,
            "target_start": start,
            "target_end": start + self.num_image_token,
            "suffix_length": len(ids) - start,
            "total_token_count": len(ids),
        }
        if start < 1 or identity["suffix_length"] <= self.num_image_token:
            raise ValueError("TARGET slot cannot define a nonempty causal prefix/suffix")
        identity["identity_sha256"] = _sha(
            json.dumps(identity, sort_keys=True, separators=(",", ":"))
        )
        return identity

    def _cached_language_logits(
        self,
        condition: PointwiseCondition,
        prompt: str,
        ids: list[int],
        input_ids: Tensor,
        embeds: Tensor,
        positions: Tensor,
    ) -> tuple[Tensor, dict[str, Any]]:
        count, total = embeds.shape[:2]
        identity = self._target_slot_identity(condition, prompt, ids, positions, count)
        condition_key = identity["condition_sha256"]
        base_identity = {
            key: value for key, value in identity.items()
            if key not in {"batch_size", "identity_sha256"}
        }
        signature = inspect.signature(self.model.language_model.forward)
        required = {"past_key_values", "use_cache"}
        if not required.issubset(signature.parameters):
            raise RuntimeError("pinned language model lacks the transformers Cache API")
        prefix_length = identity["prefix_length"]
        build_chunk_size = PREFIX_KV_CACHE_BUILD_CHUNK_SIZE
        with self._cache_lock:
            condition_entry = self._prefix_kv_cache.get(condition_key)
            if condition_entry is None:
                condition_entry = {"identity": base_identity, "batch_variants": {}}
                self._prefix_kv_cache[condition_key] = condition_entry
                while len(self._prefix_kv_cache) > self._prefix_kv_cache_limit:
                    self._prefix_kv_cache.popitem(last=False)
            elif condition_entry["identity"] != base_identity:
                raise RuntimeError("cached condition prompt/position/hash identity drifted")
            entry = condition_entry["batch_variants"].get(count)
            hit = entry is not None
            if entry is None:
                cache = _preallocated_prefix_cache(prefix_length)
                with torch.no_grad():
                    for start in range(
                        0, prefix_length, build_chunk_size
                    ):
                        end = min(
                            start + build_chunk_size,
                            prefix_length,
                        )
                        chunk_position = torch.arange(
                            start, end, device=input_ids.device
                        )
                        options: dict[str, Any] = {
                            "inputs_embeds": embeds[:, start:end].detach(),
                            "attention_mask": torch.ones_like(input_ids[:, :end]),
                            "past_key_values": cache,
                            "use_cache": True,
                            "return_dict": True,
                        }
                        if "position_ids" in signature.parameters:
                            options["position_ids"] = chunk_position.reshape(
                                1, -1
                            ).expand(count, -1)
                        if "cache_position" in signature.parameters:
                            options["cache_position"] = chunk_position
                        if "logits_to_keep" in signature.parameters:
                            options["logits_to_keep"] = 1
                        output = self.model.language_model(**options)
                        cache = getattr(output, "past_key_values", None)
                        if cache is None:
                            raise RuntimeError("prefix cache build returned no Cache")
                        if self.language_layer_allocator_trim_threshold_bytes:
                            enable_cache_update_allocator_trimming(
                                cache,
                                threshold_bytes=(
                                    self.language_layer_allocator_trim_threshold_bytes
                                ),
                            )
                        del output
                        # Temporary attention/MLP activations are dead at the block
                        # boundary. The preallocated K/V storage itself never moves.
                        self._trim_cuda_allocator_before_target()
                layers = _freeze_cache_layers(cache)
                # ``layers`` now owns the final zero-copy tensor references. Drop the
                # mutable wrapper before allocator reclamation and suffix execution.
                del cache
                if any(
                    key.shape[0] != count or key.shape[-2] != prefix_length
                    for key, _value in layers
                ):
                    raise ValueError("prefix Cache shape does not match prompt/batch identity")
                entry = {
                    "identity": identity,
                    "layers": layers,
                    "storage_fingerprint": self._cache_storage_fingerprint(layers),
                }
                condition_entry["batch_variants"][count] = entry
            elif entry["identity"] != identity:
                raise RuntimeError("cached batch prompt/position/hash identity drifted")
            condition_count = len(self._prefix_kv_cache)
        # Incremental cache growth can leave many small reserved blocks. Release only
        # inactive allocator reserve after the immutable K/V tensors are installed,
        # so the native TARGET suffix has contiguous space for its per-layer K/V cat.
        self._trim_cuda_allocator_before_target()
        before = self._cache_storage_fingerprint(entry["layers"])
        if before != entry["storage_fingerprint"]:
            raise RuntimeError("stored prefix Cache mutated before reuse")
        storage_fingerprint_sha256 = _sha(
            json.dumps(before, sort_keys=True, separators=(",", ":"))
        )
        suffix_position = torch.arange(prefix_length, total, device=input_ids.device)
        options = {
            "inputs_embeds": embeds[:, prefix_length:],
            "attention_mask": torch.ones_like(input_ids),
            "past_key_values": _readonly_prefix_cache(entry["layers"], prefix_length),
            "use_cache": False,
            "return_dict": True,
        }
        if "position_ids" in signature.parameters:
            options["position_ids"] = suffix_position.reshape(1, -1).expand(count, -1)
        if "cache_position" in signature.parameters:
            options["cache_position"] = suffix_position
        if "logits_to_keep" in signature.parameters:
            options["logits_to_keep"] = 1
        output = self.model.language_model(**options)
        if self._cache_storage_fingerprint(entry["layers"]) != before:
            raise RuntimeError("read-only prefix Cache mutated during target forward")
        metadata = {
            "prefix_kv_cache_enabled": True,
            "prefix_kv_cache_hit": hit,
            "prefix_kv_cache_contract": PREFIX_KV_CACHE_CONTRACT,
            "prefix_kv_cache_read_only": True,
            "prefix_kv_cache_condition_count": condition_count,
            "prefix_kv_cache_batch_size": count,
            "prefix_kv_cache_layer_count": len(entry["layers"]),
            "prefix_kv_cache_build_chunk_size": build_chunk_size,
            "prefix_kv_cache_build_chunks": (
                prefix_length + build_chunk_size - 1
            )
            // build_chunk_size,
            "prefix_kv_cache_build_chunk_contract": (
                PREFIX_KV_CACHE_BUILD_CHUNK_CONTRACT
            ),
            "prefix_kv_cache_storage_fingerprint_sha256": storage_fingerprint_sha256,
            **identity,
        }
        return output.logits, metadata

    def _language_forward_with_retry(
        self,
        forward: Callable[[], tuple[Tensor, dict[str, Any]]],
    ) -> tuple[Tensor, dict[str, Any]]:
        """Retry one identical language forward after a fully unwound CUDA OOM."""
        try:
            return forward()
        except torch.cuda.OutOfMemoryError:
            pass
        with self._allocator_recovery_lock:
            gc.collect()
            for index in self._cuda_device_indices:
                _synchronized_empty_cuda_cache(index)
            self._language_activation_oom_retry_count += 1
            return forward()

    def _logits_batch(
        self,
        condition: PointwiseCondition,
        targets: Sequence[Tensor],
        prompt: str,
        ids: list[int],
    ) -> tuple[Tensor, dict[str, Any], str]:
        self._activate_condition_caches(condition)
        vision_parameter = next(self.model.vision_model.parameters())
        embedding = self.model.language_model.get_input_embeddings()
        count = len(targets)
        # Extract frozen source/reference features before retaining target
        # features. With the full-FP32 38B scorer, doing this after the target
        # ViT forward overlaps two ViT feature sets and can exhaust the final
        # ~100 MiB late in a formal run even at candidate microbatch one.
        static = self._static_features(condition)
        input_ids = torch.tensor([ids], device=embedding.weight.device).expand(count, -1)
        embeds = embedding(input_ids)
        self._trim_cuda_allocator_before_target()
        pixels = torch.cat([preprocess_image(target, self.tile_size) for target in targets]).to(
            device=vision_parameter.device, dtype=vision_parameter.dtype
        )
        target_features = self._extract_target_features(pixels)
        if self.requested_compute_dtype in {
            "float16_llm_fp32_vision_head",
            "float16_vision_fp32_llm_head",
        }:
            bridge_state = self.model.mlp1._pointwise_bridge_state
            self._thread_state.vision_output_dtype = getattr(
                bridge_state, "input_dtype", None
            )
            self._thread_state.visual_bridge_output_dtype = getattr(
                bridge_state, "output_dtype", None
            )
            expected_target_dtype = (
                torch.float32
                if self.requested_compute_dtype == "float16_vision_fp32_llm_head"
                else torch.float16
            )
            if target_features.dtype != expected_target_dtype:
                raise RuntimeError("split precision projector output dtype drift")
        else:
            self._thread_state.vision_output_dtype = str(target_features.dtype)
        if target_features.shape[:2] != (count, self.num_image_token):
            raise ValueError("batched targets have unexpected visual tokens")
        rows = []
        positions = (input_ids[0] == self.image_token_id).nonzero(as_tuple=True)[0]
        for index in range(count):
            visual = torch.cat([*static, target_features[index : index + 1]])
            visual = visual.reshape(-1, embeds.shape[-1]).to(embeds)
            if self.requested_compute_dtype not in {
                "float16_llm_fp32_vision_head",
                "float16_vision_fp32_llm_head",
            }:
                self._thread_state.visual_bridge_output_dtype = str(visual.dtype)
            rows.append(embeds[index].index_copy(0, positions, visual))
        embeds = torch.stack(rows)
        # Target feature construction can leave small inactive allocator blocks
        # after the earlier pre-ViT trim. Return them before the long MI2I
        # language prefix requests their peak contiguous attention allocation.
        self._trim_cuda_allocator_before_target()
        def language_forward() -> tuple[Tensor, dict[str, Any]]:
            if self.enable_prefix_kv_cache:
                return self._cached_language_logits(
                    condition, prompt, ids, input_ids, embeds, positions
                )
            cache_metadata = {
                "prefix_kv_cache_enabled": False,
                "prefix_kv_cache_hit": False,
                "prefix_kv_cache_contract": "disabled",
            }
            options = {
                "inputs_embeds": embeds,
                "attention_mask": torch.ones_like(input_ids),
                "use_cache": False,
                "return_dict": True,
            }
            signature = inspect.signature(self.model.language_model.forward)
            if "logits_to_keep" in signature.parameters:
                options["logits_to_keep"] = 1
            output = self.model.language_model(**options)
            return output.logits, cache_metadata

        logits, cache_metadata = self._language_forward_with_retry(language_forward)
        logits_dtype = str(logits.dtype)
        self._thread_state.logits_dtype = logits_dtype
        if self.requested_compute_dtype in (
            "float32",
            "float32_tf32",
            "bfloat16_fp32_head",
            "float16_fp32_head",
            "float16_llm_fp32_vision_head",
            "float16_vision_fp32_llm_head",
        ) and logits.dtype != torch.float32:
            raise RuntimeError("native language forward discarded required FP32 logits")
        if logits.ndim != 3 or logits.shape[0] != count or logits.shape[1] not in (1, len(ids)):
            raise ValueError("unexpected batched scorer logits shape")
        return logits[:, -1].float(), cache_metadata, logits_dtype

    def score(
        self,
        condition: PointwiseCondition,
        target: Tensor,
        *,
        mode: Literal["json", "expectation"] = "expectation",
        differentiable: bool = False,
    ) -> PointwiseResult:
        if mode not in ("json", "expectation"):
            raise ValueError("mode must be json or expectation")
        if differentiable and (mode != "expectation" or not target.requires_grad):
            raise ValueError("image gradients require expectation mode and a grad-enabled target")
        if self.model.training:
            raise RuntimeError("frozen pointwise scorer must remain in eval mode")
        if self.requested_compute_dtype in (
            "float32",
            "float32_tf32",
            "bfloat16_fp32_head",
            "float16_fp32_head",
            "float16_llm_fp32_vision_head",
            "float16_vision_fp32_llm_head",
        ):
            precision = self.attestation()
            mixed = self.requested_compute_dtype in {
                "bfloat16_fp32_head", "float16_fp32_head",
                "float16_llm_fp32_vision_head",
            }
            split_fp16 = self.requested_compute_dtype == "float16_llm_fp32_vision_head"
            vision_fp16 = self.requested_compute_dtype == "float16_vision_fp32_llm_head"
            expected_body = (
                "torch.float16"
                if self.requested_compute_dtype == "float16_fp32_head"
                else "torch.bfloat16"
            )
            tf32 = self.requested_compute_dtype == "float32_tf32"
            dtype_ok = (
                precision["vision_weight_dtype"] == "torch.float16"
                and precision["projector_weight_dtype"] == "torch.float32"
                and precision["language_body_weight_dtype"] == "torch.float32"
                and precision["head_weight_dtype"] == "torch.float32"
                and getattr(self.model.mlp1, "_pointwise_fp32_bridge", False)
                if vision_fp16
                else
                precision["vision_weight_dtype"] == "torch.float32"
                and precision["projector_weight_dtype"] == "torch.float16"
                and precision["language_body_weight_dtype"] == "torch.float16"
                and precision["head_weight_dtype"] == "torch.float32"
                and getattr(self.model.language_model.lm_head, "_pointwise_fp32_head", False)
                if split_fp16
                else
                (
                    precision["body_weight_dtype"] == expected_body
                    and precision["head_weight_dtype"] == "torch.float32"
                    and getattr(self.model.language_model.lm_head, "_pointwise_fp32_head", False)
                )
                if mixed
                else precision["weight_dtype"] == "torch.float32"
            )
            if (
                not dtype_ok
                or precision["tf32_matmul_allowed"] is not tf32
                or precision["tf32_cudnn_allowed"] is not tf32
                or precision["float32_matmul_precision"] != ("high" if tf32 else "highest")
                or precision["nvidia_tf32_override"] != ("1" if tf32 else "0")
            ):
                raise RuntimeError("FP32 diagnostic precision state changed; refusing to score")
        return self.score_batch(
            [condition], [target], mode=mode, differentiable=differentiable
        )[0]

    def score_batch(
        self,
        conditions: Sequence[PointwiseCondition],
        targets: Sequence[Tensor],
        *,
        mode: Literal["json", "expectation"] = "expectation",
        differentiable: bool = False,
    ) -> list[PointwiseResult]:
        """One true model batch with independent outputs and per-target gradients.

        A batch is deliberately restricted to one shared condition. This is the
        K-candidate training unit and enables safe reuse of detached source/reference
        features without mixing candidates in the visible judge prompt.
        """
        if len(conditions) != len(targets) or not targets:
            raise ValueError("nonempty matching condition/target sequences are required")
        condition = conditions[0]
        # Tensor-valued dataclass equality is ambiguous; compare canonical identities.
        first = self._condition_cache_key(condition)
        if any(self._condition_cache_key(other) != first for other in conditions[1:]):
            # Retain the general independent-scoring API for unrelated monitor cases.
            return [
                self.score(other, target, mode=mode, differentiable=differentiable)
                for other, target in zip(conditions, targets, strict=True)
            ]
        if mode not in ("json", "expectation"):
            raise ValueError("mode must be json or expectation")
        if differentiable and (
            mode != "expectation" or any(not target.requires_grad for target in targets)
        ):
            raise ValueError("image gradients require expectation mode and grad-enabled targets")
        if self.model.training:
            raise RuntimeError("frozen pointwise scorer must remain in eval mode")
        if self.requested_compute_dtype in (
            "float32",
            "float32_tf32",
            "bfloat16_fp32_head",
            "float16_fp32_head",
            "float16_llm_fp32_vision_head",
            "float16_vision_fp32_llm_head",
        ):
            precision = self.attestation()
            mixed = self.requested_compute_dtype in {
                "bfloat16_fp32_head", "float16_fp32_head",
                "float16_llm_fp32_vision_head",
            }
            split_fp16 = self.requested_compute_dtype == "float16_llm_fp32_vision_head"
            vision_fp16 = self.requested_compute_dtype == "float16_vision_fp32_llm_head"
            expected_body = (
                "torch.float16"
                if self.requested_compute_dtype == "float16_fp32_head"
                else "torch.bfloat16"
            )
            tf32 = self.requested_compute_dtype == "float32_tf32"
            dtype_ok = (
                precision["vision_weight_dtype"] == "torch.float16"
                and precision["projector_weight_dtype"] == "torch.float32"
                and precision["language_body_weight_dtype"] == "torch.float32"
                and precision["head_weight_dtype"] == "torch.float32"
                and getattr(self.model.mlp1, "_pointwise_fp32_bridge", False)
                if vision_fp16
                else
                precision["vision_weight_dtype"] == "torch.float32"
                and precision["projector_weight_dtype"] == "torch.float16"
                and precision["language_body_weight_dtype"] == "torch.float16"
                and precision["head_weight_dtype"] == "torch.float32"
                and getattr(self.model.language_model.lm_head, "_pointwise_fp32_head", False)
                if split_fp16
                else
                precision["body_weight_dtype"] == expected_body
                and precision["head_weight_dtype"] == "torch.float32"
                and getattr(self.model.language_model.lm_head, "_pointwise_fp32_head", False)
                if mixed
                else precision["weight_dtype"] == "torch.float32"
            )
            if (
                not dtype_ok
                or precision["tf32_matmul_allowed"] is not tf32
                or precision["tf32_cudnn_allowed"] is not tf32
                or precision["float32_matmul_precision"] != ("high" if tf32 else "highest")
                or precision["nvidia_tf32_override"] != ("1" if tf32 else "0")
            ):
                raise RuntimeError("pointwise scorer precision state changed; refusing to score")
        prepared = [self._prepare(condition, target) for target in targets]
        roles, prompt, ids = prepared[0][1:]
        if any(item[1:] != (roles, prompt, ids) for item in prepared[1:]):
            raise ValueError("batched prompt/role/token structure differs")
        with torch.set_grad_enabled(differentiable), ExitStack() as precision_context:
            if self.requested_compute_dtype in (
                "float32",
                "float32_tf32",
                "bfloat16_fp32_head",
                "float16_fp32_head",
                "float16_llm_fp32_vision_head",
                "float16_vision_fp32_llm_head",
            ):
                # Every attested precision path rejects inherited ambient AMP.
                for device_type in ("cpu", "cuda"):
                    precision_context.enter_context(torch.autocast(device_type, enabled=False))
            logits, cache_metadata, logits_dtype = self._logits_batch(
                condition, targets, prompt, ids
            )
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError("nonfinite pointwise reward logits")
            score_logits = logits[:, self.score_token_ids]
            probs = score_logits.softmax(-1)
            mass = (torch.logsumexp(score_logits, 1) - torch.logsumexp(logits, 1)).exp()
            if bool((mass.detach() < self.min_score_token_mass).any()):
                raise RuntimeError("insufficient score-token probability mass")
            expected = (probs * probs.new_tensor([1, 2, 3, 4, 5])).sum(1)
            discrete = score_logits.argmax(1).detach() + 1
        results = []
        for index, target in enumerate(targets):
            value = expected[index] if mode == "expectation" else expected.new_tensor(
                float(discrete[index])
            )
            attestation = self.attestation()
            attestation["logits_dtype_observed"] = logits_dtype
            metadata = {
                **attestation, **cache_metadata,
                "prompt_sha256": _sha(prompt),
                "score_position": len(ids) - 1, "prompt_token_count": len(ids),
                "roles": roles, "patch_counts": [1] * len(prepared[index][0]),
                "input_shapes": [list(image.shape) for image in prepared[index][0]],
                "score_token_ids": self.score_token_ids,
                "readout": "constrained_greedy_json" if mode == "json" else "conditional_expected",
                "true_batch_size": len(targets), "candidate_index": index,
            }
            results.append(PointwiseResult(
                value, expected[index], int(discrete[index]), probs[index], mass[index],
                json.dumps({"score": int(discrete[index])}), metadata
            ))
        return results
