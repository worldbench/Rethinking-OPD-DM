"""Backend-neutral judge request interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class JudgeRequest:
    request_id: str
    prompt: str
    candidate_image: Path
    criteria: tuple[str, ...]
    source_image: Path | None = None
    reference_images: tuple[Path, ...] = ()
    reference_roles: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = None


class JudgeBackend(Protocol):
    @property
    def backend_id(self) -> str: ...

    @property
    def model(self) -> str: ...

    def score(self, request: JudgeRequest) -> dict[str, Any]: ...
