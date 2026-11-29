"""Immutable registries used by methods and backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Generic, Mapping, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class Registry(Generic[T]):
    """A small immutable name-to-factory registry.

    ``with_entry`` returns a new registry, so extending a research checkout does
    not mutate process-global state or silently change another experiment.
    """

    kind: str
    _entries: Mapping[str, Callable[..., T]] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )

    def with_entry(self, name: str, factory: Callable[..., T]) -> "Registry[T]":
        normalized = self._normalize(name)
        if normalized in self._entries:
            raise ValueError(f"{self.kind} {normalized!r} is already registered")
        entries = {**self._entries, normalized: factory}
        return Registry(self.kind, MappingProxyType(entries))

    def resolve(self, name: str) -> Callable[..., T]:
        normalized = self._normalize(name)
        try:
            return self._entries[normalized]
        except KeyError as exc:
            available = ", ".join(self.names()) or "<none>"
            raise KeyError(
                f"Unknown {self.kind} {name!r}; available {self.kind}s: {available}"
            ) from exc

    def create(self, name: str, *args: Any, **kwargs: Any) -> T:
        return self.resolve(name)(*args, **kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    @staticmethod
    def _normalize(name: str) -> str:
        normalized = str(name).strip().lower().replace("-", "")
        if not normalized:
            raise ValueError("Registry names cannot be empty")
        return normalized
