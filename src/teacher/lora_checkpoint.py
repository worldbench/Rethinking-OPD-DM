"""Fail-closed LoRA shape checks for checkpoint-bound generation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path


_OPD_CHECKPOINT_FORMAT = "rethinkopd-task-teacher-lora-v3"


def _positive_int(mapping: Mapping[str, object], key: str, *, context: str) -> int:
    try:
        value = int(mapping.get(key, 0))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} {key} must be a positive integer") from error
    if value <= 0:
        raise ValueError(f"{context} {key} must be a positive integer")
    return value


def _completed_opd_hparams(
    card: Mapping[str, object], *, inferred_rank: int
) -> tuple[int, int] | None:
    """Resolve current dimensions only for an unambiguous completed OPD card.

    Older formal checkpoints inherited their initialization bundle's top-level
    ``judge_rl`` record.  That record describes the rank-64 source bundle, not
    the rank-32 adapter saved by OPD.  Completed OPD cards have enough separate
    evidence to recover the current dimensions from ``opd_initialization``.
    """

    artifacts = card.get("artifacts")
    opd = card.get("opd")
    initialization = card.get("opd_initialization")
    training_state_sha = (
        artifacts.get("training_state_sha256")
        if isinstance(artifacts, Mapping)
        else None
    )
    current = opd.get("current_adapter") if isinstance(opd, Mapping) else None
    opd_signal = (
        "opd" in card
        or "opd_initialization" in card
        or current is not None
    )
    if not opd_signal:
        return None

    strong_opd_evidence = (
        card.get("format") == _OPD_CHECKPOINT_FORMAT
        and isinstance(opd, Mapping)
        and bool(opd)
        and isinstance(artifacts, Mapping)
        and isinstance(training_state_sha, str)
        and len(training_state_sha) == 64
        and all(character in "0123456789abcdef" for character in training_state_sha)
        and isinstance(initialization, Mapping)
    )
    if not strong_opd_evidence:
        raise ValueError(
            "Ambiguous OPD checkpoint card lacks format-v3, OPD, training-state, "
            "or initialization-dimension evidence"
        )

    initialization_rank = _positive_int(
        initialization, "target_rank", context="OPD initialization"
    )
    initialization_alpha = _positive_int(
        initialization, "target_alpha", context="OPD initialization"
    )
    if current is None:
        if inferred_rank != initialization_rank:
            raise ValueError(
                "Legacy OPD initialization dimensions disagree with checkpoint tensors: "
                f"initialization=({initialization_rank}, {initialization_alpha}), "
                f"inferred_rank={inferred_rank}"
            )
        return initialization_rank, initialization_alpha
    if not isinstance(current, Mapping):
        raise ValueError("OPD current_adapter metadata must be a mapping")

    current_rank = _positive_int(current, "rank", context="OPD current adapter")
    current_alpha = _positive_int(current, "alpha", context="OPD current adapter")
    if (current_rank, current_alpha) != (
        initialization_rank,
        initialization_alpha,
    ):
        raise ValueError(
            "OPD current adapter dimensions disagree with initialization target: "
            f"current=({current_rank}, {current_alpha}), "
            f"initialization=({initialization_rank}, {initialization_alpha})"
        )
    if inferred_rank != current_rank:
        raise ValueError(
            "OPD current adapter dimensions disagree with checkpoint tensors: "
            f"current=({current_rank}, {current_alpha}), inferred_rank={inferred_rank}"
        )
    if "judge_rl" in card:
        raise ValueError(
            "Ambiguous OPD checkpoint card contains both current_adapter and top-level judge_rl"
        )
    return current_rank, current_alpha


def checkpoint_lora_hparams(
    checkpoint: Path,
    *,
    configured_rank: int,
    configured_alpha: int,
    target_modules: Sequence[str],
    allow_cross_route_checkpoint: bool,
) -> tuple[int, int]:
    """Return hash-bound adapter dimensions without relaxing target compatibility."""

    from safetensors.torch import load_file

    lora_path = checkpoint / "pytorch_lora_weights.safetensors"
    state = load_file(str(lora_path))
    ranks: set[int] = set()
    matched_targets: set[str] = set()
    expected_targets = set(target_modules)
    module_sides: dict[str, set[str]] = {}
    for key, value in state.items():
        side = None
        marker = None
        for candidate in ("A", "B"):
            token = f".lora_{candidate}."
            if token in key:
                side, marker = candidate, token
                break
        if side is None or marker is None:
            raise ValueError(f"Unexpected non-LoRA tensor in checkpoint: {key}")
        module = key.split(marker, 1)[0].removeprefix("transformer.")
        matches = {target for target in expected_targets if module.endswith(target)}
        if len(matches) != 1:
            raise ValueError(
                f"Checkpoint LoRA target {module!r} is not uniquely compatible with "
                f"configured targets {sorted(expected_targets)}"
            )
        matched_targets.update(matches)
        module_sides.setdefault(module, set()).add(side)
        if value.ndim != 2:
            raise ValueError(f"LoRA tensor must be rank-2: {key} {tuple(value.shape)}")
        ranks.add(int(value.shape[0] if side == "A" else value.shape[1]))
    if not state or len(ranks) != 1 or next(iter(ranks), 0) <= 0:
        raise ValueError(f"Checkpoint LoRA tensors have inconsistent ranks: {sorted(ranks)}")
    missing_sides = sorted(
        module for module, sides in module_sides.items() if sides != {"A", "B"}
    )
    if missing_sides:
        raise ValueError(f"Checkpoint LoRA modules lack paired A/B tensors: {missing_sides[:3]}")
    if matched_targets != expected_targets:
        missing = sorted(expected_targets - matched_targets)
        raise ValueError(f"Checkpoint lacks configured LoRA targets: {missing}")
    inferred_rank = next(iter(ranks))
    card = json.loads((checkpoint / "TEACHER_CARD.json").read_text(encoding="utf-8"))
    opd_hparams = _completed_opd_hparams(card, inferred_rank=inferred_rank)
    if opd_hparams is not None:
        return opd_hparams
    judge_rl = card.get("judge_rl")
    if judge_rl is not None and not isinstance(judge_rl, Mapping):
        raise ValueError("Teacher-card judge_rl metadata must be a mapping")
    if isinstance(judge_rl, Mapping):
        exported_rank = _positive_int(
            judge_rl, "exported_rank", context="judge_rl export"
        )
        exported_alpha = _positive_int(
            judge_rl, "exported_alpha", context="judge_rl export"
        )
        if exported_rank != inferred_rank:
            raise ValueError(
                "Hash-validated teacher-card LoRA dimensions disagree with checkpoint tensors: "
                f"card=({exported_rank}, {exported_alpha}), inferred_rank={inferred_rank}"
            )
        return exported_rank, exported_alpha
    if not allow_cross_route_checkpoint:
        if inferred_rank != configured_rank:
            raise ValueError(
                f"Configured LoRA rank {configured_rank} does not match checkpoint rank "
                f"{inferred_rank}: {lora_path}"
            )
        return configured_rank, configured_alpha
    if inferred_rank != configured_rank:
        raise TypeError(
            "Cross-route checkpoint rank differs from route config, but the hash-validated "
            "teacher card has no judge_rl export dimensions"
        )
    return configured_rank, configured_alpha
