"""Conditioned OPD bridge built on the native teacher edit-token contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from src.data import PromptRecord
from src.teacher.edit_conditioning import (
    EditConditionBatch,
    EncodedEditCondition,
    PackedEditCondition,
    pack_edit_condition,
)

TEACHER_BUNDLE_LORA = "pytorch_lora_weights.safetensors"
TEACHER_BUNDLE_CARD = "TEACHER_CARD.json"


def is_teacher_bundle(path: str | Path | None) -> bool:
    """Return whether ``path`` is a native, evaluator-compatible teacher bundle."""

    if path in (None, ""):
        return False
    root = Path(str(path))
    return (root / TEACHER_BUNDLE_LORA).is_file() or (root / TEACHER_BUNDLE_CARD).is_file()


def validate_teacher_bundle(path: str | Path, *, backbone: str) -> dict[str, Any]:
    """Validate the native SFT bundle and its hash-bound LoRA before model allocation."""

    root = Path(path)
    card_path = root / TEACHER_BUNDLE_CARD
    lora_path = root / TEACHER_BUNDLE_LORA
    if not card_path.is_file():
        raise FileNotFoundError(card_path)
    if not lora_path.is_file():
        raise FileNotFoundError(lora_path)
    card = json.loads(card_path.read_text(encoding="utf-8"))
    if card.get("format") not in {
        "rethinkopd-task-teacher-lora-v3",
        "rethinkopd-post-rl-teacher-lora-v1",
    }:
        raise ValueError(f"Unsupported teacher bundle format: {card.get('format')!r}")
    if card.get("backbone") != backbone:
        raise ValueError(
            f"Teacher bundle backbone {card.get('backbone')!r} does not match {backbone!r}"
        )
    expected = (card.get("artifacts") or {}).get("lora_sha256")
    actual = hashlib.sha256(lora_path.read_bytes()).hexdigest()
    if expected != actual:
        raise ValueError(f"Teacher bundle LoRA hash mismatch: {lora_path}")
    return card


def load_teacher_bundle_lora(
    model,
    path: str | Path,
    *,
    backbone: str,
    adapter_name: str = "default",
    target_rank: int | None = None,
    target_alpha: int | None = None,
) -> dict[str, Any]:
    """Load a teacher LoRA into an existing PEFT adapter.

    Formal E1 students use rank 32 while the already-exported fused RL
    initialization bundles have rank 64.  When ``target_rank`` is smaller,
    reduce the effective LoRA update with a deterministic low-rank SVD before
    handing it to PEFT.  Teacher adapters are loaded without reduction.
    """

    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    root = Path(path)
    card = validate_teacher_bundle(root, backbone=backbone)
    state = _bundle_lora_state(root, load_file)
    if not state:
        raise RuntimeError(f"Teacher bundle has no LoRA tensors: {root}")
    if target_rank is not None:
        source_rank = _lora_state_rank(state)
        source_alpha = _bundle_lora_alpha(card, source_rank)
        resolved_target_alpha = int(target_alpha or source_alpha)
        if int(target_rank) != source_rank or resolved_target_alpha != source_alpha:
            state = _reduce_lora_state_rank(
                state,
                target_rank=int(target_rank),
                source_alpha=source_alpha,
                target_alpha=resolved_target_alpha,
            )
    result = set_peft_model_state_dict(model, state, adapter_name=adapter_name)
    unexpected = tuple(getattr(result, "unexpected_keys", ()) or ())
    if unexpected:
        raise ValueError(f"Unexpected teacher-bundle LoRA keys: {unexpected[:5]}")
    set_adapter = getattr(model, "set_adapter", None)
    if callable(set_adapter):
        set_adapter(adapter_name)
    return card


def load_teacher_bundle_lora_average(
    model,
    paths: Sequence[str | Path],
    *,
    backbone: str,
    target_rank: int | None = None,
    target_alpha: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Load the equal-weight mean of hash-validated bundle LoRA tensors.

    The bundles must use the same base model, LoRA rank, and target modules.  The
    averaging is done in float32 before casting back to the first bundle's dtype.
    """

    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    roots = tuple(Path(path) for path in paths)
    if len(roots) < 2:
        raise ValueError("LoRA averaging requires at least two teacher bundles")
    cards = tuple(validate_teacher_bundle(root, backbone=backbone) for root in roots)
    base_identities = {
        (
            card.get("backbone"),
            card.get("base_model"),
            card.get("base_model_revision"),
        )
        for card in cards
    }
    if len(base_identities) != 1:
        raise ValueError("LoRA initialization bundles use different base models")
    states = tuple(_bundle_lora_state(root, load_file) for root in roots)
    first_keys = set(states[0])
    if not first_keys:
        raise RuntimeError("Teacher bundle has no LoRA tensors")
    for root, state in zip(roots[1:], states[1:]):
        if set(state) != first_keys:
            raise ValueError(f"LoRA tensor keys differ across initialization bundles: {root}")
        for key in first_keys:
            if tuple(state[key].shape) != tuple(states[0][key].shape):
                raise ValueError(
                    f"LoRA tensor shapes differ across initialization bundles: {key}"
                )
    count = float(len(states))
    averaged = {
        key: sum(state[key].float() for state in states).div(count).to(states[0][key].dtype)
        for key in sorted(first_keys)
    }
    if target_rank is not None:
        source_ranks = {_lora_state_rank(state) for state in states}
        if len(source_ranks) != 1:
            raise ValueError("LoRA initialization bundles use different ranks")
        source_alphas = {_bundle_lora_alpha(card, next(iter(source_ranks))) for card in cards}
        if len(source_alphas) != 1:
            raise ValueError("LoRA initialization bundles use different alpha values")
        source_rank = next(iter(source_ranks))
        source_alpha = next(iter(source_alphas))
        resolved_target_alpha = int(target_alpha or source_alpha)
        if source_rank != int(target_rank) or source_alpha != resolved_target_alpha:
            averaged = _reduce_lora_state_rank(
                averaged,
                target_rank=int(target_rank),
                source_alpha=source_alpha,
                target_alpha=resolved_target_alpha,
            )
    result = set_peft_model_state_dict(model, averaged, adapter_name="default")
    unexpected = tuple(getattr(result, "unexpected_keys", ()) or ())
    if unexpected:
        raise ValueError(f"Unexpected averaged teacher-bundle LoRA keys: {unexpected[:5]}")
    set_adapter = getattr(model, "set_adapter", None)
    if callable(set_adapter):
        set_adapter("default")
    return cards


def student_initialization_sources(options: Mapping[str, Any]) -> tuple[str, ...]:
    """Normalize the student initialization option without hiding multiple sources."""

    raw = options.get("student_lora_sources")
    if raw in (None, ""):
        raw = options.get("student_lora")
    if raw in (None, ""):
        return ()
    if isinstance(raw, (str, Path)):
        return (str(raw),)
    if not isinstance(raw, Sequence) or isinstance(raw, (bytes, bytearray)):
        raise TypeError("student_lora_sources must be a path or a sequence of paths")
    sources = tuple(str(path) for path in raw if str(path).strip())
    if not sources:
        raise ValueError("student_lora_sources must contain at least one path")
    return sources


def validate_fused_rl_bundle(card: Mapping[str, Any], path: str | Path) -> None:
    """Require the rank-expanded specialist+RL-delta LoRA exported by RL."""

    judge_rl = card.get("judge_rl")
    if not isinstance(judge_rl, Mapping):
        raise TypeError(
            f"Student initialization is not an exported dual-LoRA RL bundle: {path}"
        )
    source_rank = int(judge_rl.get("source_rank", 0))
    exported_rank = int(judge_rl.get("exported_rank", 0))
    raw_delta_rank = judge_rl.get("rl_delta_rank")
    # Older immutable teacher cards recorded the exact fusion sentence and
    # source/exported ranks, but omitted the redundant delta-rank field.
    # Recover that rank from the exported concatenation instead of rejecting a
    # valid RL bundle at formal-run startup.
    if raw_delta_rank is not None:
        delta_rank = int(raw_delta_rank)
    else:
        fusion = str(judge_rl.get("fusion", "")).casefold()
        legacy_concat = "concatenation" in fusion and "rl-delta lora" in fusion
        delta_rank = exported_rank - source_rank if legacy_concat else 0
    if (
        min(source_rank, delta_rank, exported_rank) <= 0
        or source_rank + delta_rank != exported_rank
    ):
        raise ValueError(
            f"Student initialization bundle does not contain a fused dual-LoRA: {path}"
        )


def _bundle_lora_state(root: Path, loader) -> dict[str, torch.Tensor]:
    state = loader(str(root / TEACHER_BUNDLE_LORA))
    return {key.removeprefix("transformer."): value for key, value in state.items()}


def _bundle_lora_alpha(card: Mapping[str, Any], rank: int) -> int:
    opd = card.get("opd")
    current = opd.get("current_adapter") if isinstance(opd, Mapping) else None
    if isinstance(current, Mapping):
        current_rank = int(current.get("rank", 0))
        if current_rank != rank:
            raise ValueError("OPD checkpoint LoRA rank does not match its current-adapter card")
        alpha = int(current.get("alpha", 0))
    elif isinstance(judge_rl := card.get("judge_rl"), Mapping) and judge_rl.get(
        "exported_alpha"
    ) is not None:
        alpha = int(judge_rl["exported_alpha"])
    elif card.get("lora_alpha") is not None:
        alpha = int(card["lora_alpha"])
    else:
        # A native PEFT checkpoint without an explicit alpha uses the rank as
        # its historical default.  This branch is not used by the formal RL
        # bundles, whose exported alpha is hash-bound in judge_rl.
        alpha = int(rank)
    if alpha <= 0:
        raise ValueError(f"Teacher bundle has invalid LoRA alpha: {alpha}")
    return alpha


def _lora_state_rank(state: Mapping[str, torch.Tensor]) -> int:
    ranks = {
        int(value.shape[0])
        for key, value in state.items()
        if ".lora_A." in key and value.ndim == 2
    }
    if not ranks or len(ranks) != 1:
        raise ValueError(f"LoRA tensors have inconsistent ranks: {sorted(ranks)}")
    return next(iter(ranks))


def _reduce_lora_state_rank(
    state: Mapping[str, torch.Tensor],
    *,
    target_rank: int,
    source_alpha: int,
    target_alpha: int,
) -> dict[str, torch.Tensor]:
    """Truncate effective ``alpha / rank * B @ A`` updates without dense SVD."""

    source_rank = _lora_state_rank(state)
    if target_rank <= 0 or target_rank > source_rank:
        raise ValueError(
            f"LoRA rank reduction requires 0 < target_rank <= source_rank; "
            f"got {target_rank} <= {source_rank}"
        )
    if source_alpha <= 0 or target_alpha <= 0:
        raise ValueError("LoRA alpha values must be positive")
    reduced = dict(state)
    seen: set[str] = set()
    scale = (float(source_alpha) / source_rank) / (float(target_alpha) / target_rank)
    if target_rank == source_rank:
        for key, value in state.items():
            if ".lora_B." in key:
                reduced[key] = (value.float() * scale).to(value.dtype)
        return reduced

    for key, a_value in state.items():
        if ".lora_A." not in key or key in seen:
            continue
        prefix, suffix = key.split(".lora_A.", 1)
        b_key = f"{prefix}.lora_B.{suffix}"
        if b_key not in state:
            raise ValueError(f"LoRA tensor pair is incomplete: {key}")
        b_value = state[b_key]
        if a_value.ndim != 2 or b_value.ndim != 2:
            raise ValueError(f"LoRA tensors must be rank-2: {key}")
        if a_value.shape[0] != source_rank or b_value.shape[1] != source_rank:
            raise ValueError(f"LoRA tensor rank mismatch in pair: {key}")
        # QR reduces the SVD to a source-rank square core. This avoids forming
        # the full output-by-input dense matrix for every transformer layer.
        a = a_value.float()
        b = b_value.float()
        q_b, r_b = torch.linalg.qr(b, mode="reduced")
        q_a, r_a = torch.linalg.qr(a.transpose(0, 1), mode="reduced")
        core = (r_b @ r_a.transpose(0, 1)) * scale
        u, singular, vh = torch.linalg.svd(core, full_matrices=False)
        keep = min(target_rank, singular.shape[0])
        root = singular[:keep].clamp_min(0).sqrt()
        reduced[b_key] = ((q_b @ u[:, :keep]) * root.unsqueeze(0)).to(b_value.dtype)
        reduced[key] = (
            (root.unsqueeze(1) * vh[:keep, :]) @ q_a.transpose(0, 1)
        ).to(a_value.dtype)
        seen.update((key, b_key))
    return reduced


def validate_teacher_edit_adapter(path: str | Path, card: dict[str, Any]) -> Path:
    """Validate the SD3.5 native edit embedding paired with a teacher bundle."""

    root = Path(path)
    adapter = root / "EDIT_ADAPTER.safetensors"
    if not adapter.is_file():
        raise FileNotFoundError(adapter)
    expected = (card.get("artifacts") or {}).get("edit_adapter_sha256")
    actual = hashlib.sha256(adapter.read_bytes()).hexdigest()
    if expected != actual:
        raise ValueError(f"Teacher bundle edit-adapter hash mismatch: {adapter}")
    return adapter


def prompt_record_mode(sample: PromptRecord) -> str:
    """Infer the canonical modality without silently discarding image inputs."""

    has_source = sample.source_image not in (None, "")
    has_references = bool(sample.reference_images)
    if has_source and has_references:
        raise ValueError("PromptRecord cannot contain both source_image and reference_images")
    if has_references:
        if len(sample.reference_images) < 2:
            raise ValueError("MI2I PromptRecord requires at least two reference_images")
        if len(sample.reference_images) > 10:
            raise ValueError("MI2I PromptRecord supports at most ten reference_images")
        inferred = "mi2i"
    elif has_source:
        inferred = "i2i"
    else:
        inferred = "t2i"
    route = str(sample.route or "").upper()
    declared = next(
        (
            mode
            for prefix, mode in (("MI2I-", "mi2i"), ("I2I-", "i2i"), ("T2I-", "t2i"))
            if route.startswith(prefix)
        ),
        None,
    )
    if declared is not None and declared != inferred:
        raise ValueError(
            f"Route {sample.route} requires {declared} inputs, got inferred mode {inferred}"
        )
    return inferred


def prompt_record_row(sample: PromptRecord) -> dict[str, Any]:
    """Convert the backend-neutral record into the teacher image-loader schema."""

    mode = prompt_record_mode(sample)
    raw_roles = sample.metadata.get("reference_roles") or ()
    if isinstance(raw_roles, str):
        try:
            decoded = json.loads(raw_roles)
            raw_roles = decoded if isinstance(decoded, list) else [raw_roles]
        except json.JSONDecodeError:
            raw_roles = [part.strip() for part in raw_roles.split("|") if part.strip()]
    return {
        "input_mode": mode,
        "prompt": sample.prompt,
        "target_image": None,
        "source_image": sample.source_image,
        "reference_images": list(sample.reference_images),
        "reference_roles": list(raw_roles),
    }


def prompt_record_signature(sample: PromptRecord) -> str:
    """Bind a trajectory to the exact prompt and ordered condition identifiers."""

    row = prompt_record_row(sample)
    sample_id = str(sample.metadata.get("sample_id") or "")
    if sample_id:
        # Formal zero-copy records can contain TarMember objects or embedded
        # image bytes, neither of which belongs in a JSON signature.  Their
        # frozen release already binds them to this stable sample ID.
        payload = {
            "sample_id": sample_id,
            "route": sample.route,
            "input_mode": row["input_mode"],
            "prompt": row["prompt"],
        }
        return hashlib.sha256(
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    payload = {
        "input_mode": row["input_mode"],
        "prompt": row["prompt"],
        "source_image": row["source_image"],
        "reference_images": row["reference_images"],
        "reference_roles": row["reference_roles"],
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def pack_opd_edit_condition(
    batch: EditConditionBatch,
    encoded: EncodedEditCondition,
    noisy_target: torch.Tensor,
    *,
    backbone: str,
    patch_size: int,
) -> PackedEditCondition:
    """Pack clean conditions first and the sole noisy/predicted target last."""

    if not encoded.condition_latents:
        raise ValueError("Conditioned OPD packing requires at least one condition image")
    normalized = str(backbone).lower()
    if normalized not in {"sd35", "zimage"}:
        raise ValueError(f"Unsupported conditioned OPD backbone: {backbone}")
    packed = pack_edit_condition(
        batch,
        replace(encoded, target_latent=noisy_target),
        noisy_target,
        patch_size=patch_size,
        sequence_multiple=32 if normalized == "zimage" else 1,
    )
    expected_mask = tuple([0] * len(encoded.condition_latents) + [1])
    if packed.image_noise_mask != expected_mask:
        raise RuntimeError("Conditioned OPD must noise only the final target segment")
    if packed.target_token_offset != packed.token_offsets[-1]:
        raise RuntimeError("Conditioned OPD target segment must be last")
    if any(offset.kind != "condition" for offset in packed.token_offsets[:-1]):
        raise RuntimeError("Conditioned OPD condition segments must precede the target")
    return packed


def assert_state_sample_binding(extras: dict[str, Any] | Any, sample: PromptRecord) -> None:
    """Reject using a conditioned trajectory with a different prompt/condition set."""

    expected = extras.get("condition_signature") if extras is not None else None
    actual = prompt_record_signature(sample)
    if expected != actual:
        raise ValueError("Trajectory condition binding does not match PromptRecord")
