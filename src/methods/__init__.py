"""Public on-policy distillation methods."""
from src.methods.base import DistillationMethod
from src.methods.danceopd import DanceOPDMethod
from src.methods.diffusionopd import DiffusionOPDMethod
from src.methods.flowopd import FlowOPDMethod
from src.methods.prefixopd import PrefixOPDMethod
from src.registry import Registry


def build_method_registry() -> Registry[DistillationMethod]:
    return (
        Registry[DistillationMethod]("method")
        .with_entry("danceopd", DanceOPDMethod)
        .with_entry("flowopd", FlowOPDMethod)
        .with_entry("diffusionopd", DiffusionOPDMethod)
        .with_entry("prefixopd", PrefixOPDMethod)
        .with_entry("capabilitylocalizedopd", PrefixOPDMethod)
    )


__all__ = [
    "DistillationMethod",
    "DanceOPDMethod",
    "FlowOPDMethod",
    "DiffusionOPDMethod",
    "PrefixOPDMethod",
    "build_method_registry",
]
