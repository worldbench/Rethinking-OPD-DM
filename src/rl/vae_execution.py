"""Exact VAE decoder precision/determinism contract for OPSD reward VJPs."""

from __future__ import annotations

import os
from typing import Any

import torch

VAE_EXECUTION_MODES = (
    "bf16_default",
    "bf16_deterministic",
    "fp32_deterministic",
)
CUBLAS_DETERMINISTIC_WORKSPACE = ":4096:8"


def mode_dtype(mode: str) -> torch.dtype:
    if mode not in VAE_EXECUTION_MODES:
        raise ValueError("unknown VAE execution mode")
    return torch.float32 if mode == "fp32_deterministic" else torch.bfloat16


def expected_vae_execution(mode: str) -> dict[str, Any]:
    dtype = mode_dtype(mode)
    deterministic = mode != "bf16_default"
    return {
        "mode": mode,
        "requested_dtype": str(dtype),
        "actual_dtype": str(dtype),
        "observed_decoder_output_dtype": "torch.float32",
        "deterministic_algorithms": deterministic,
        "cudnn_deterministic": deterministic,
        "cudnn_benchmark": False,
        "cublas_workspace_config": (
            CUBLAS_DETERMINISTIC_WORKSPACE if deterministic else None
        ),
        "tf32_matmul_allowed": False,
        "tf32_cudnn_allowed": False,
        "nvidia_tf32_override": "0",
        "cuda_initialized_before_contract": False,
        "float32_matmul_precision": "highest",
    }


def configure_vae_execution(mode: str) -> tuple[torch.dtype, dict[str, Any]]:
    """Freeze the process-wide decoder contract before its first CUDA operation."""

    dtype = mode_dtype(mode)
    initialized = torch.cuda.is_initialized()
    if initialized:
        raise RuntimeError("VAE execution contract must precede CUDA initialization")
    deterministic = mode != "bf16_default"
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("VAE execution requires NVIDIA_TF32_OVERRIDE=0 before CUDA")
    if deterministic and workspace != CUBLAS_DETERMINISTIC_WORKSPACE:
        raise RuntimeError("deterministic VAE requires its pre-exec CUBLAS workspace")
    if not deterministic and workspace is not None:
        raise RuntimeError("default VAE mode inherited a CUBLAS workspace contract")
    if not deterministic and torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("default VAE mode inherited deterministic algorithms")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    value = {
        **expected_vae_execution(mode),
        "cuda_initialized_before_contract": initialized,
    }
    validate_vae_execution(value, expected_mode=mode)
    return dtype, value


def validate_vae_execution(
    value: Any, *, expected_mode: str | None = None
) -> dict[str, Any]:
    """Reject equal-but-invalid attestations rather than trusting parity alone."""

    if not isinstance(value, dict):
        raise TypeError("VAE execution attestation is not an object")
    mode = value.get("mode")
    if expected_mode is not None and mode != expected_mode:
        raise ValueError("VAE execution mode differs from the frozen contract")
    expected = expected_vae_execution(str(mode))
    if value != expected:
        raise ValueError("VAE execution attestation differs from the exact recipe")
    return dict(value)


def execution_environment(env: dict[str, str], mode: str) -> dict[str, str]:
    """Return a child environment whose CUBLAS contract is explicit, never ambient."""

    mode_dtype(mode)
    result = dict(env)
    result["NVIDIA_TF32_OVERRIDE"] = "0"
    if mode == "bf16_default":
        result.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        result["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_DETERMINISTIC_WORKSPACE
    return result


def attest_runtime_vae_execution(
    contract: Any, vae: Any, *, observed_output_dtype: str
) -> dict[str, Any]:
    """Re-read runtime flags and every floating VAE tensor before durable evidence."""

    mode = contract.get("mode") if isinstance(contract, dict) else None
    dtype = mode_dtype(str(mode))
    floating = [
        value.dtype
        for value in (*tuple(vae.parameters()), *tuple(vae.buffers()))
        if value.is_floating_point()
    ]
    observed = {
        "mode": mode,
        "requested_dtype": str(dtype),
        "actual_dtype": str(dtype) if floating and all(value == dtype for value in floating) else None,
        "observed_decoder_output_dtype": observed_output_dtype,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "cuda_initialized_before_contract": contract.get("cuda_initialized_before_contract")
        if isinstance(contract, dict)
        else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    validate_vae_execution(observed, expected_mode=str(mode))
    if observed != contract:
        raise RuntimeError("runtime VAE execution drifted from its pre-CUDA contract")
    return observed
