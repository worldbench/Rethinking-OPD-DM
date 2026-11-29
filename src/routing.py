"""Hard routing: one semantically valid teacher per sample."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass, replace
from operator import index as integer_index

from src.data import PromptRecord


@dataclass(frozen=True)
class Route:
    name: str
    teacher: str
    weight: float = 1.0
    anchor_teacher: str | None = None
    query_bias: str | None = None
    query_k: int | None = None
    query_weighting: str | None = None
    hard_teacher_routes: tuple[str, ...] = ()
    teacher_dispatch: str = "fixed"


class HardRouter:
    """Resolve exactly one route; never average teacher fields."""

    def __init__(
        self,
        routes: Iterable[Route],
        *,
        require_explicit_route: bool = True,
        seed: int = 2026,
    ) -> None:
        route_tuple = tuple(routes)
        if not route_tuple:
            raise ValueError("At least one route is required")
        if any(route.weight < 0 for route in route_tuple):
            raise ValueError("Route weights must be non-negative")
        if sum(route.weight for route in route_tuple) <= 0:
            raise ValueError("At least one route must have positive weight")
        route_map = {route.name: route for route in route_tuple}
        if len(route_map) != len(route_tuple):
            raise ValueError("Route names must be unique")
        self._routes = route_tuple
        self._route_map = route_map
        self._require_explicit_route = require_explicit_route
        self._rng = random.Random(seed)

    @property
    def routes(self) -> tuple[Route, ...]:
        return self._routes

    def accumulation_routes(self, names=None) -> tuple[Route, ...]:
        """Return the hard-route set for one optimizer update.

        A repeated name is intentional: it expresses the official weighted
        route schedule (for example OCR:GenEval = 1:3) without blending teacher
        fields for an individual sample.
        """

        if names is None:
            return self._routes
        routes = []
        for name in names:
            try:
                routes.append(self._route_map[str(name)])
            except KeyError as exc:
                raise KeyError(f"Unknown accumulation route {name!r}") from exc
        if not routes:
            raise ValueError("routing.accumulation_groups must contain at least one route")
        return tuple(routes)

    @classmethod
    def from_config(cls, config) -> HardRouter:
        routes = tuple(
            Route(
                name=str(item.name),
                teacher=str(item.teacher),
                weight=float(item.get("weight", 1.0)),
                anchor_teacher=item.get("anchor_teacher"),
                query_bias=item.get("query_bias"),
                query_k=int(item.query_k) if item.get("query_k") is not None else None,
                query_weighting=(
                    str(item.query_weighting).lower()
                    if item.get("query_weighting") is not None
                    else None
                ),
                hard_teacher_routes=tuple(
                    str(value) for value in item.get("hard_teacher_routes", ())
                ),
                teacher_dispatch=str(
                    item.get(
                        "teacher_dispatch",
                        "round_robin" if item.get("hard_teacher_routes") else "fixed",
                    )
                ).lower(),
            )
            for item in config.routes
        )
        return cls(
            routes,
            require_explicit_route=bool(config.require_explicit_route),
            seed=int(config.get("seed", 2026)),
        )

    def resolve(self, sample: PromptRecord) -> Route:
        if sample.route:
            try:
                route = self._route_map[sample.route]
            except KeyError as exc:
                available = ", ".join(sorted(self._route_map))
                raise KeyError(
                    f"Sample references unknown route {sample.route!r}; available: {available}"
                ) from exc
        else:
            if self._require_explicit_route:
                raise ValueError(
                    "Hard-route mode requires an explicit route on each sample; "
                    "refusing to pair a prompt with a random teacher"
                )
            route = self._rng.choices(
                self._routes,
                weights=[route.weight for route in self._routes],
                k=1,
            )[0]
        if not route.hard_teacher_routes:
            return route
        if route.teacher_dispatch != "round_robin":
            raise ValueError(
                f"Unsupported hard teacher dispatch: {route.teacher_dispatch!r}"
            )
        dispatch_index = sample.metadata.get("hard_route_index")
        if dispatch_index is None:
            raise ValueError(
                "round_robin hard teacher routing requires sample metadata "
                "'hard_route_index'"
            )
        try:
            position = integer_index(dispatch_index)
        except TypeError as exc:
            raise ValueError("hard_route_index must be a non-negative integer") from exc
        if isinstance(dispatch_index, bool) or position < 0:
            raise ValueError("hard_route_index must be a non-negative integer")
        teacher = route.hard_teacher_routes[position % len(route.hard_teacher_routes)]
        return replace(route, teacher=teacher)
