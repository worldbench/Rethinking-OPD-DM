"""Resolve frozen asset locators without downloading mutable data during judging."""

from __future__ import annotations

from pathlib import Path


class AssetResolver:
    def __init__(self, roots: tuple[str | Path, ...] = ()) -> None:
        self._roots = tuple(Path(root) for root in roots)

    def resolve(self, locator: str | None) -> Path | None:
        if locator in (None, ""):
            return None
        value = str(locator)
        direct = Path(value)
        if direct.is_file():
            return direct.resolve()
        if value.startswith("hf://datasets/"):
            relative = value.removeprefix("hf://datasets/").replace("@", "/", 1)
            for root in self._roots:
                candidate = root / relative
                if candidate.is_file():
                    return candidate.resolve()
        else:
            for root in self._roots:
                candidate = root / value
                if candidate.is_file():
                    return candidate.resolve()
        raise FileNotFoundError(
            f"Asset is not materialized: {value}. Add its dataset root with --asset-root."
        )
