"""Environment expansion for portable YAML recipes."""
from __future__ import annotations
import os
import re
from collections.abc import Mapping

_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

def expand_environment(value):
    if isinstance(value, str):
        def replace(match):
            name = match.group(1)
            if not os.environ.get(name):
                raise ValueError(f"Set {name} before loading this configuration")
            return os.environ[name]
        return _PATTERN.sub(replace, value)
    if isinstance(value, Mapping):
        return {key: expand_environment(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [expand_environment(item) for item in value]
    return value
