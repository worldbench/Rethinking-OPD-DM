"""Model dtype and checkpoint helpers shared by real backends."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch


def resolve_dtype(name: str) -> torch.dtype:
    normalized = str(name or "bf16").lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16"}:
        return torch.float16
    return torch.float32


def collect_trainable_parameters(
    model: torch.nn.Module, *, promote_to_fp32: bool = False
) -> tuple[torch.nn.Parameter, ...]:
    """Collect trainable tensors and optionally promote them for FP16 GradScaler."""

    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if promote_to_fp32:
        for parameter in parameters:
            parameter.data = parameter.data.float()
    return parameters


def load_checkpoint_into_model(model: torch.nn.Module, path: str) -> None:
    """Load a full/partial checkpoint but reject silent zero-tensor matches."""

    raw = _load_state_dict(path)
    model_keys = set(model.state_dict())
    candidates = [raw]
    for prefix in ("model.", "transformer.", "model.diffusion_model."):
        candidates.append(
            {
                key.removeprefix(prefix): value
                for key, value in raw.items()
            }
        )
    state = max(candidates, key=lambda item: len(model_keys.intersection(item)))
    if not model_keys.intersection(state):
        raise ValueError(f"Checkpoint {path!r} has no tensor names matching the transformer")
    model.load_state_dict(state, strict=False)


def load_lora_file_into_model(
    model: torch.nn.Module,
    path: str,
    *,
    rank: int | None = None,
    alpha: int | None = None,
    target_modules: Sequence[str],
) -> None:
    """Inject and load a single-file PEFT LoRA with fail-fast validation."""

    from peft import LoraConfig

    state = _normalize_lora_state_dict(_load_state_dict(path))
    inferred_rank = _infer_lora_rank(state)
    adapter_rank = inferred_rank if rank is None else int(rank)
    if adapter_rank <= 0:
        raise ValueError("LoRA rank must be positive")
    if adapter_rank != inferred_rank:
        raise ValueError(
            f"Configured LoRA rank {adapter_rank} does not match checkpoint rank "
            f"{inferred_rank}: {path}"
        )
    adapter_alpha = adapter_rank if alpha is None else int(alpha)
    if isinstance(target_modules, str):
        raise TypeError("LoRA target_modules must be a sequence of module names, not a string")
    targets = tuple(target_modules)
    if adapter_alpha <= 0 or not targets:
        raise ValueError("LoRA alpha and target_modules must be non-empty and positive")
    if not hasattr(model, "add_adapter"):
        raise TypeError("Model does not support PEFT adapter injection")
    model.add_adapter(
        LoraConfig(
            r=adapter_rank,
            lora_alpha=adapter_alpha,
            target_modules=list(targets),
        )
    )
    model_state = model.state_dict()
    model_keys = set(model_state)
    matched = model_keys.intersection(state)
    if not matched:
        raise ValueError(f"LoRA checkpoint {path!r} has no tensor names matching the model")
    unmatched = set(state).difference(model_keys)
    if unmatched:
        sample = ", ".join(sorted(unmatched)[:3])
        raise ValueError(f"LoRA checkpoint {path!r} has unmatched tensors: {sample}")
    mismatched = [
        key for key in matched if tuple(model_state[key].shape) != tuple(state[key].shape)
    ]
    if mismatched:
        sample = ", ".join(sorted(mismatched)[:3])
        raise ValueError(f"LoRA checkpoint {path!r} has mismatched tensor shapes: {sample}")
    model.load_state_dict(state, strict=False)


def save_lora_adapter(model: torch.nn.Module, output_dir: str | Path) -> None:
    """Save adapter tensors/config only, never the multi-GB frozen base model."""

    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    active = getattr(model, "active_adapter", "default")
    if isinstance(active, (tuple, list)):
        if len(active) != 1:
            raise ValueError("Exactly one active student adapter is required")
        active = active[0]
    state = get_peft_model_state_dict(model, adapter_name=str(active))
    if not state:
        raise RuntimeError("No PEFT adapter tensors were found while saving")
    cpu_state = {str(key): value.detach().cpu().contiguous() for key, value in state.items()}
    save_file(cpu_state, str(output / "adapter_model.safetensors"))

    configs = getattr(model, "peft_config", None)
    if not configs or str(active) not in configs:
        raise RuntimeError("Active PEFT adapter config is unavailable")
    configs[str(active)].save_pretrained(output)


def _load_state_dict(path: str) -> dict[str, torch.Tensor]:
    checkpoint = Path(path)
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(checkpoint))
    else:
        raw = torch.load(str(checkpoint), map_location="cpu")
    if not isinstance(raw, dict):
        raise TypeError(f"Checkpoint did not contain a state dict: {path}")
    for key in ("state_dict", "model", "transformer"):
        if isinstance(raw.get(key), dict):
            raw = raw[key]
            break
    return {str(key).removeprefix("module."): value for key, value in raw.items()}


def _normalize_lora_state_dict(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    normalized = {}
    for key, value in state.items():
        name = key
        for prefix in ("model.diffusion_model.", "model.", "transformer.", "diffusion_model."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        name = name.replace(".lora_A.weight", ".lora_A.default.weight")
        name = name.replace(".lora_B.weight", ".lora_B.default.weight")
        normalized[name] = value
    return normalized


def _infer_lora_rank(state: dict[str, torch.Tensor]) -> int:
    ranks = {
        int(value.shape[0]) for key, value in state.items() if ".lora_A." in key and value.ndim == 2
    }
    if not ranks:
        raise ValueError("LoRA checkpoint has no rank-bearing lora_A tensors")
    if len(ranks) != 1:
        raise ValueError(f"LoRA checkpoint contains inconsistent ranks: {sorted(ranks)}")
    return ranks.pop()
