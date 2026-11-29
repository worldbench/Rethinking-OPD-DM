"""Strict GPU identity formatting for reward-service attestation."""
import re
GPU_UUID = re.compile(
    r"(?:GPU-)?([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)

def canonical_gpu_uuid(value: object) -> str:
    """Normalize torch/NVML GPU UUID spellings without accepting fuzzy IDs."""

    if not isinstance(value, str):
        raise TypeError("GPU UUID must be a string")
    match = GPU_UUID.fullmatch(value)
    if match is None:
        raise ValueError("GPU UUID does not use the strict NVIDIA UUID format")
    return "GPU-" + match.group(1).lower()
