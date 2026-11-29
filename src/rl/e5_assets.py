"""Resolve relative image locators beside a public condition package."""
from pathlib import Path

def resolve_i2i_source(locator: str, package_path: Path) -> Path:
    original = Path(locator).expanduser()
    mapped = original.resolve() if original.is_absolute() else (package_path.parent / original).resolve()
    if mapped.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError(f"Unsupported source image: {locator}")
    if not mapped.is_file():
        raise FileNotFoundError(mapped)
    return mapped
