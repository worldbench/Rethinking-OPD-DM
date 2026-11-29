"""Intermediate-feature capture shared by real-model backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch


def forward_with_representations(
    model: torch.nn.Module,
    layer_indices: Sequence[int],
    forward: Callable[[], Any],
    *,
    output_selector: Callable[[Any], Any] | None = None,
) -> tuple[Any, dict[str, torch.Tensor]]:
    """Run ``forward`` while capturing selected transformer block outputs."""

    if not layer_indices:
        return forward(), {}
    blocks = transformer_blocks(model)
    outputs: dict[str, torch.Tensor] = {}
    handles = []
    for index in layer_indices:
        if index < 0 or index >= len(blocks):
            raise ValueError(f"Representation layer {index} is outside [0, {len(blocks) - 1}]")
        key = f"layer_{index}"

        def capture(_module, _inputs, output, *, name=key):
            if output_selector is not None:
                output = output_selector(output)
            outputs[name] = _as_tensor(output)

        handles.append(blocks[index].register_forward_hook(capture))
    try:
        result = forward()
    finally:
        for handle in handles:
            handle.remove()
    expected = {f"layer_{index}" for index in layer_indices}
    if set(outputs) != expected:
        raise RuntimeError(
            f"Failed to capture representation layers: expected={sorted(expected)} "
            f"captured={sorted(outputs)}"
        )
    return result, outputs


def transformer_blocks(model: torch.nn.Module) -> Sequence[torch.nn.Module]:
    """Return the ordered primary transformer blocks through common wrappers."""

    current = model
    visited: set[int] = set()
    while id(current) not in visited:
        visited.add(id(current))
        for name in ("transformer_blocks", "layers", "blocks"):
            candidate = getattr(current, name, None)
            if isinstance(candidate, (torch.nn.ModuleList, torch.nn.Sequential)):
                return candidate
        module = getattr(current, "module", None)
        if isinstance(module, torch.nn.Module) and module is not current:
            current = module
            continue
        base_model = getattr(current, "base_model", None)
        wrapped = getattr(base_model, "model", None)
        if isinstance(wrapped, torch.nn.Module) and wrapped is not current:
            current = wrapped
            continue
        base = getattr(current, "base", None)
        if isinstance(base, torch.nn.Module) and base is not current:
            current = base
            continue
        break
    raise ValueError(
        "Could not locate transformer blocks; expected transformer_blocks, layers, or blocks"
    )


def transformer_block_count(model: torch.nn.Module) -> int:
    """Return the runtime block count used to derive diagnostic layer depths."""

    return len(transformer_blocks(model))


# Kept for callers from early internal revisions; new diagnostics use the public name.
_transformer_blocks = transformer_blocks


def _as_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, Mapping):
        for item in value.values():
            try:
                return _as_tensor(item)
            except TypeError:
                continue
    if isinstance(value, (tuple, list)):
        if value and all(isinstance(item, torch.Tensor) for item in value):
            tensors = list(value)
            if all(item.shape == tensors[0].shape for item in tensors):
                return torch.stack(tensors)
        for item in value:
            try:
                return _as_tensor(item)
            except TypeError:
                continue
    raise TypeError(f"Transformer block output has no tensor representation: {type(value)!r}")
