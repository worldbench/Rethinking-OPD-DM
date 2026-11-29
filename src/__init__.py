"""Unified, extensible visual on-policy distillation research framework."""

from src.config import ConfigNode, load_config, load_config_stack
from src.engine import RethinkOPDEngine

__all__ = ["ConfigNode", "RethinkOPDEngine", "load_config", "load_config_stack"]
__version__ = "1.0.0"
