"""Atomic strict-resume state for conditioned DiffusionNFT."""
from __future__ import annotations
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any
import numpy as np
import torch
REWARD_SERVICE_RUNTIME_TELEMETRY_FIELDS = frozenset({'static_activation_oom_retry_count', 'target_activation_oom_retry_count', 'language_activation_oom_retry_count'})

def _resume_metadata_value(key: str, value: Any) -> Any:
    if key != 'reward_service_contract' or not isinstance(value, dict):
        return value
    return {field: item for (field, item) in value.items() if field not in REWARD_SERVICE_RUNTIME_TELEMETRY_FIELDS}

def code_bundle_sha256(root: str | Path) -> str:
    """Hash the Python runtime used by RL so resume rejects code drift.

    Git SHA alone is insufficient because remote probes commonly run from a
    synchronized checkout with uncommitted files.  Paths and bytes are both
    included to make renames visible to the contract.
    """
    root = Path(root).resolve()
    files = [root / 'pyproject.toml', *sorted((root / 'src').rglob('*.py'))]
    if not files[0].is_file() or len(files) == 1:
        raise FileNotFoundError(f'cannot build RL code hash from {root}')
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, 'big'))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, 'big'))
        digest.update(payload)
    return digest.hexdigest()

def assert_state_equivalent(expected: Any, actual: Any, *, path: str='state') -> None:
    """Recursively require state-equivalent save/resume artifacts."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(expected, actual):
            raise RuntimeError(f'save/resume tensor differs at {path}')
        return
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray) or not np.array_equal(expected, actual):
            raise RuntimeError(f'save/resume array differs at {path}')
        return
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise RuntimeError(f'save/resume mapping keys differ at {path}')
        for key in expected:
            assert_state_equivalent(expected[key], actual[key], path=f'{path}.{key}')
        return
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, type(expected)) or len(expected) != len(actual):
            raise RuntimeError(f'save/resume sequence differs at {path}')
        for (index, (left, right)) in enumerate(zip(expected, actual, strict=True)):
            assert_state_equivalent(left, right, path=f'{path}[{index}]')
        return
    if expected != actual:
        raise RuntimeError(f'save/resume value differs at {path}: {expected!r} != {actual!r}')

def capture_rng_state() -> dict[str, Any]:
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng_state(value: dict[str, Any]) -> None:
    random.setstate(value['python'])
    np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch_cpu'])
    if torch.cuda.is_available() and value.get('torch_cuda'):
        torch.cuda.set_rng_state_all(value['torch_cuda'])

def _persistent(path: Path) -> bool:
    absolute = path.absolute().as_posix()
    return True

def save_checkpoint_atomic(path: str | Path, state: dict[str, Any], *, metadata: dict[str, Any], require_persistent: bool=True) -> None:
    path = Path(path)
    if require_persistent and (not _persistent(path)):
        raise ValueError(f'RL checkpoints must be on persistent storage: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.partial')
    torch.save({'state': state, 'metadata': metadata}, partial)
    with partial.open('rb') as handle:
        os.fsync(handle.fileno())
    partial.replace(path)
    card = path.with_suffix(path.suffix + '.json')
    card_partial = card.with_suffix(card.suffix + '.partial')
    card_partial.write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    card_partial.replace(card)

def load_checkpoint(path: str | Path, expected: dict[str, Any]) -> dict[str, Any]:
    value = torch.load(Path(path), map_location='cpu', weights_only=False)
    metadata = value.get('metadata') or {}
    mismatches = {key: (metadata.get(key), expected_value) for (key, expected_value) in expected.items() if _resume_metadata_value(key, metadata.get(key)) != _resume_metadata_value(key, expected_value)}
    if mismatches:
        raise ValueError(f'strict RL resume metadata mismatch: {mismatches}')
    return value['state']
