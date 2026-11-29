"""Unified training entrypoint."""

from __future__ import annotations

import argparse

from src.config import load_config_stack
from src.engine import RethinkOPDEngine
from src.methods import build_method_registry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run visual OPD training")
    parser.add_argument(
        "--config",
        action="append",
        help="YAML config path; repeat to compose files left-to-right",
    )
    parser.add_argument("--output-dir", help="Override training.output_dir")
    parser.add_argument(
        "--resume-from", help="Strictly resume a formal run from one of its checkpoints"
    )
    parser.add_argument(
        "--stop-after-step",
        type=int,
        help="Pause a formal run after saving this configured checkpoint",
    )
    parser.add_argument(
        "--list-methods", action="store_true", help="Print registered methods and exit"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate config and registries without training"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_methods:
        print("\n".join(build_method_registry().names()))
        return
    if not args.config:
        raise SystemExit("--config is required unless --list-methods is used")
    overrides = {"training": {"output_dir": args.output_dir}} if args.output_dir else None
    config = load_config_stack(args.config, overrides=overrides)
    engine = RethinkOPDEngine(
        config,
        resume_from=args.resume_from,
        stop_after_step=args.stop_after_step,
    )
    if args.dry_run:
        engine.validate()
        print(
            f"[RethinkOPD] dry run passed: method={config.method.name} "
            f"backend={config.backend.name}",
            flush=True,
        )
        return
    engine.run()


if __name__ == "__main__":
    main()
