"""Reward/preference and joint RL entry point with strict same-run resume."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import yaml
from src.rl.e5_config import load_e5_rl_config


def _write_contracts(config, *, resume: bool) -> None:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    resolved = output / "resolved_config.yaml"
    selection = output / "SELECTION_CONTRACT.json"
    normalization_record = output / "REWARD_NORMALIZATION.json"
    resolved_value = dict(config.raw)
    resolved_value.update(
        {
            "initialization_archive": str(config.initialization_archive),
            "teacher_config": str(config.teacher_config),
            "output_dir": str(config.output_dir),
            "data_package": str(config.data_package),
            "max_updates": config.max_updates,
        }
    )
    resolved_text = yaml.safe_dump(resolved_value, sort_keys=True)
    selection_value = {
        "version": 1,
        "selection": "formal-e5-train-prefix-v1",
        "seed": config.seed,
        "data_package": str(config.data_package),
        "data_package_sha256": config.dataset_manifest_sha256,
        "routes": [
            {
                "logical_route": route.logical_route,
                "rows": route.rows,
                "components": list(route.components),
                "normalizations": [str(path) for path in route.normalization_paths],
            }
            for route in config.routes
        ],
        "initialization": {
            "archive": str(config.initialization_archive),
            "role": config.initialization_role,
        },
        "reward_normalization_sha256": dict(config.normalization_sha256 or {}),
    }
    if getattr(config, "reward_processing", "standardized") == "raw":
        selection_value["reward_processing"] = "raw_route_local_online_scale"
        selection_value["reward_service_config"] = str(config.reward_service_config)
        selection_value["reward_service_config_sha256"] = config.reward_service_config_sha256
        selection_value["reward_service_bindings"] = dict(config.reward_service_bindings)
    selection_text = json.dumps(selection_value, indent=2, sort_keys=True) + "\n"
    if getattr(config, "reward_processing", "standardized") == "raw":
        normalization_value = {
            "version": 1,
            "mode": "raw_no_offline_normalization",
            "routes": {route.logical_route: {} for route in config.routes},
        }
    else:
        normalization_value = {
            "version": 1,
            "routes": {
                route.logical_route: {
                    component: {
                        "path": str(path),
                        "sha256": (config.normalization_sha256 or {})[
                            f"{route.logical_route}:{component}"
                        ],
                        "record": normalization.to_dict(),
                    }
                    for component, path, normalization in zip(
                        route.components,
                        route.normalization_paths,
                        config.normalizations_for(route.logical_route).values(),
                        strict=True,
                    )
                }
                for route in config.routes
            },
        }
    normalization_text = json.dumps(normalization_value, indent=2, sort_keys=True) + "\n"
    if resume and any(not path.is_file() for path in (resolved, selection, normalization_record)):
        raise FileNotFoundError("E5 resume output lacks frozen run contracts")
    if not resume and any(output.iterdir()):
        raise FileExistsError(f"fresh E5 output directory is not empty: {output}")
    for path, text in (
        (resolved, resolved_text),
        (selection, selection_text),
        (normalization_record, normalization_text),
    ):
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise ValueError(f"strict resume contract changed: {path}")
        if not path.exists():
            path.write_text(text, encoding="utf-8")

def _freeze_reward_service_bindings(output: Path, bindings: dict, *, resume: bool) -> None:
    path = output / "REWARD_SERVICE_BINDINGS.json"
    text = json.dumps({"version": 1, "routes": bindings}, indent=2, sort_keys=True) + "\n"
    if resume and not path.is_file():
        raise FileNotFoundError("Resume output lacks frozen reward service bindings")
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Reward service binding changed during strict resume")
    if not path.exists():
        path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--config", required=True)
    validate.add_argument("--check-files", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--resume-from")
    args = parser.parse_args()
    config = load_e5_rl_config(args.config, require_files=args.command == "run" or args.check_files)
    if args.command == "validate":
        print(
            f"[E5] valid {config.run_id}: {config.condition_pool_size} rows, "
            f"{config.max_updates} updates"
        )
        return
    if args.resume_from and Path(args.resume_from).resolve().parent != config.output_dir.resolve():
        raise ValueError("Strict resume requires a checkpoint from the configured output directory")
    global_rank = int(os.environ.get("RANK", "0"))
    if global_rank == 0:
        _write_contracts(config, resume=bool(args.resume_from))
        with (config.output_dir / "LIFECYCLE.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "resume" if args.resume_from else "start",
                "run_id": config.run_id, "seed": config.seed,
                "rows": config.condition_pool_size,
                "initialization_archive": str(config.initialization_archive)}) + "\n")
    from src.rl.e5_runner import E5DiffusionNFTRunner
    runner = E5DiffusionNFTRunner(config)
    if runner.accelerator.is_main_process:
        _freeze_reward_service_bindings(config.output_dir,
            runner._reward_service_bindings(), resume=bool(args.resume_from))
    runner.accelerator.wait_for_everyone()
    if args.resume_from:
        runner.resume(args.resume_from)
    runner.run()
    if runner.accelerator.is_main_process:
        completion = {
            "version": 1,
            "status": "complete",
            "experiment": config.experiment,
            "run_id": config.run_id,
            "stage": config.stage,
            "seed": config.seed,
            "updates": runner.update,
            "rows": config.condition_pool_size,
            "data_routes": {route.logical_route: route.rows for route in config.routes},
            "initialization_archive": str(config.initialization_archive),
            "initialization_role": config.initialization_role,
            "checkpoint": "post-rl.pt",
            "teacher_bundle": "post-rl-teacher",
        }
        (config.output_dir / "RUN_COMPLETE.json").write_text(
            json.dumps(completion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with lifecycle.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**completion, "event": "complete"}, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
