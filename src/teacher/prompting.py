"""Tokenizer-aware edit prompt budgeting that never drops reference labels."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptBudget:
    text: str
    encoder_texts: tuple[str, ...]
    truncated: bool
    token_counts: tuple[int, ...]
    limits: tuple[int, ...]
    label_modes: tuple[str, ...]

    def card_metadata(self) -> dict[str, Any]:
        return {
            "truncated": self.truncated,
            "token_counts": list(self.token_counts),
            "limits": list(self.limits),
            "label_modes": list(self.label_modes),
            "policy": "full-roles-in-primary-encoder_compact-indices-in-short-encoders_"
            "then-instruction-head-tail",
        }


def _token_ids(tokenizer, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def _clean_role(role: str) -> str:
    return re.sub(r"[\[\]\s]+", "_", role.strip()).strip("_") or "reference"


def budget_edit_prompt(
    instruction: str,
    roles: tuple[str, ...],
    tokenizer_limits: tuple[tuple[Any, int], ...],
) -> PromptBudget:
    """Keep every reference index and preserve full roles in the primary encoder.

    SD3 has two 77-token CLIP encoders plus a longer T5 encoder. Ten verbose role
    labels cannot always fit in CLIP, so short encoders receive every reference
    index (``REF_0..REF_9``) while the final/primary encoder retains every full
    ``REF_n=role`` label. Only the instruction is head-tail truncated.
    """
    if not tokenizer_limits:
        raise ValueError("At least one tokenizer budget is required")
    labels = ";".join(f"REF_{index}={_clean_role(role)}" for index, role in enumerate(roles))
    full_prefix = f"{labels} Instruction:".strip()
    compact_labels = ",".join(f"REF_{index}" for index in range(len(roles)))
    compact_prefix = f"Refs={compact_labels} Instruction:".strip()
    range_prefix = (
        f"Refs=REF_0..REF_{len(roles) - 1} Instruction:" if roles else "Refs=none Instruction:"
    )
    words = instruction.strip().split()
    if not words:
        raise ValueError("Instruction must not be empty")

    texts: list[str] = []
    counts: list[int] = []
    modes: list[str] = []
    any_truncated = False
    primary_index = len(tokenizer_limits) - 1
    for index, (tokenizer, limit) in enumerate(tokenizer_limits):
        first_character = instruction.strip()[0]
        prefix = full_prefix
        mode = "full_roles"
        if len(_token_ids(tokenizer, prefix)) >= limit:
            if index == primary_index:
                raise ValueError(
                    "Full reference roles exceed the primary tokenizer budget; "
                    "shorten reference_roles"
                )
            prefix = compact_prefix
            mode = "all_indices"

        # The full labels may fit exactly while consuming every token that the
        # instruction needs.  Compact short encoders in that case too; the
        # primary semantic encoder continues to carry the full roles.
        if (
            index != primary_index
            and mode == "full_roles"
            and len(_token_ids(tokenizer, f"{prefix} {first_character}")) > limit
        ):
            prefix = compact_prefix
            mode = "all_indices"

        # A long variable-reference list can technically fit by itself while
        # leaving no token for the instruction.  Short encoders only need an
        # unambiguous declaration that every reference index is present; use
        # an inclusive range in that case.  The primary encoder still retains
        # every full REF_n=role label above.
        if (
            index != primary_index
            and mode == "all_indices"
            and len(_token_ids(tokenizer, f"{prefix} {first_character}")) > limit
        ):
            prefix = range_prefix
            mode = "all_indices_range"
        if len(_token_ids(tokenizer, f"{prefix} {first_character}")) > limit:
            raise ValueError("Reference labels leave no room for the core instruction")

        def shortened_candidate(
            parts: list[str], keep: int, separator: str, current_prefix: str
        ) -> str:
            head_count = (keep + 1) // 2
            tail_count = keep // 2
            tail = parts[-tail_count:] if tail_count else []
            shortened = parts[:head_count] + ["…"] + tail
            return f"{current_prefix} {separator.join(shortened)}"

        candidate = f"{prefix} {' '.join(words)}"
        count = len(_token_ids(tokenizer, candidate))
        truncated = count > limit
        if truncated:
            low, high = 1, max(1, len(words) - 1)
            best: tuple[str, int] | None = None
            while low <= high:
                keep = (low + high) // 2
                attempt = shortened_candidate(words, keep, " ", prefix)
                attempt_count = len(_token_ids(tokenizer, attempt))
                if attempt_count <= limit:
                    best = (attempt, attempt_count)
                    low = keep + 1
                else:
                    high = keep - 1
            # Chinese and other no-whitespace instructions are a single "word".
            # Fall back to character head/tail budgeting instead of aborting a run.
            if best is None:
                characters = list(instruction.strip())
                low, high = 1, max(1, len(characters) - 1)
                while low <= high:
                    keep = (low + high) // 2
                    attempt = shortened_candidate(characters, keep, "", prefix)
                    attempt_count = len(_token_ids(tokenizer, attempt))
                    if attempt_count <= limit:
                        best = (attempt, attempt_count)
                        low = keep + 1
                    else:
                        high = keep - 1
            if best is None:
                # Head-tail ellipsis itself may consume the final available
                # token.  Preserve at least the instruction head rather than
                # aborting a many-hour distributed run on one rare sample.
                attempt = f"{prefix} {first_character}"
                attempt_count = len(_token_ids(tokenizer, attempt))
                if attempt_count <= limit:
                    best = (attempt, attempt_count)
            if best is None:
                raise ValueError("Reference labels leave no room for the core instruction")
            candidate, count = best
        texts.append(candidate)
        counts.append(count)
        modes.append(mode)
        any_truncated = any_truncated or truncated

    # The primary encoder is the long semantic encoder (T5 for SD3, the sole
    # tokenizer for Z-Image), so use its text for provenance and Z-Image calls.
    text = texts[primary_index]
    limits = tuple(limit for _, limit in tokenizer_limits)
    return PromptBudget(
        text=text,
        encoder_texts=tuple(texts),
        truncated=any_truncated,
        token_counts=tuple(counts),
        limits=limits,
        label_modes=tuple(modes),
    )
