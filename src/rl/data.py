"""Deterministic condition and K-candidate sampling."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

SEED = 2026


def candidate_seed(
    route: str,
    condition_id: str,
    outer_iteration: int,
    candidate_index: int,
    *,
    seed: int = SEED,
) -> int:
    payload = f"{seed}:{route}:{condition_id}:{outer_iteration}:{candidate_index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


@dataclass
class GroupSampler:
    condition_ids: tuple[str, ...]
    route: str
    candidates_per_condition: int = 6
    seed: int = SEED
    epoch: int = 0
    cursor: int = 0
    _cached_epoch: int | None = field(default=None, init=False, repr=False)
    _cached_order: list[str] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.condition_ids or len(set(self.condition_ids)) != len(self.condition_ids):
            raise ValueError("condition IDs must be non-empty and unique")
        if self.candidates_per_condition not in {6, 24}:
            raise ValueError("conditioned RL candidate groups must use K=6 or official OPSD K=24")
        if self.seed != SEED:
            raise ValueError("group sampler seed must be 2026")

    def _build_order(self) -> list[str]:
        values = list(self.condition_ids)
        random.Random(f"{self.seed}:{self.route}:{self.epoch}").shuffle(values)
        return values

    def _order(self) -> list[str]:
        if self._cached_epoch != self.epoch:
            self._cached_order = self._build_order()
            self._cached_epoch = self.epoch
        return self._cached_order

    def next_group(self, outer_iteration: int) -> list[dict[str, Any]]:
        order = self._order()
        if self.cursor >= len(order):
            self.epoch += 1
            self.cursor = 0
            order = self._order()
        condition_id = order[self.cursor]
        self.cursor += 1
        return [
            {
                "route": self.route,
                "condition_id": condition_id,
                "candidate_index": index,
                "candidate_seed": candidate_seed(
                    self.route, condition_id, outer_iteration, index, seed=self.seed
                ),
            }
            for index in range(self.candidates_per_condition)
        ]

    def state_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, value: dict[str, Any]) -> None:
        if int(value["seed"]) != self.seed:
            raise ValueError("sampler checkpoint seed mismatch")
        self.epoch = int(value["epoch"])
        self.cursor = int(value["cursor"])


@dataclass
class AlternatingRouteGroupSampler(GroupSampler):
    """Alternate homogeneous T2I/Edit optimizer updates."""

    route_by_id: Mapping[str, str] = field(default_factory=dict)
    groups_per_update: int = 100

    def __post_init__(self) -> None:
        super().__post_init__()
        if set(self.route_by_id) != set(self.condition_ids):
            raise ValueError("alternating sampler requires a route for every condition")
        counts = {route: sum(value == route for value in self.route_by_id.values())
                  for route in ("T2I-GENERAL", "I2I-GENERAL")}
        if (
            self.groups_per_update <= 0
            or len(self.condition_ids) != sum(counts.values())
            or counts["T2I-GENERAL"] != counts["I2I-GENERAL"]
            or counts["T2I-GENERAL"] % self.groups_per_update
        ):
            raise ValueError("alternating sampler requires equal T2I and Edit pools")

    def _build_order(self) -> list[str]:
        pools: dict[str, list[str]] = {}
        for route in ("T2I-GENERAL", "I2I-GENERAL"):
            values = [item for item in self.condition_ids if self.route_by_id[item] == route]
            random.Random(f"{self.seed}:{self.route}:{route}:{self.epoch}").shuffle(values)
            pools[route] = values
        width = self.groups_per_update
        t2i_blocks = [pools["T2I-GENERAL"][start : start + width]
                      for start in range(0, len(pools["T2I-GENERAL"]), width)]
        edit_blocks = [pools["I2I-GENERAL"][start : start + width]
                       for start in range(0, len(pools["I2I-GENERAL"]), width)]
        return [item for pair in zip(t2i_blocks, edit_blocks, strict=True)
                for block in pair for item in block]
