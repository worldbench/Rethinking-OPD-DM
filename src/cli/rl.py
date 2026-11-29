"""CLI for conditioned DiffusionNFT validation and training."""

from __future__ import annotations

import argparse
import gc
import json

import torch

from src.rl.checkpoint import assert_state_equivalent
from src.rl.config import load_rl_config
from src.rl.reward_client import validate_reward_attestation
from src.rl.runner import DiffusionNFTRunner, validate_rl_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--config", required=True)
    validate.add_argument("--check-files", action="store_true")
    run = subparsers.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--max-conditions", type=int)
    run.add_argument("--max-updates", type=int)
    run.add_argument("--resume-from")
    run.add_argument("--require-save-resume", action="store_true")
    run.add_argument("--probe-count", type=int)
    export = subparsers.add_parser("export")
    export.add_argument("--config", required=True)
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    return parser.parse_args()


def apply_run_contract(args: argparse.Namespace, config) -> None:
    """Resolve probe defaults while forbidding formal recipe shortening."""

    diagnostic_probe = "probes" in tuple(part.lower() for part in config.output_dir.parts)
    if not diagnostic_probe:
        if args.max_conditions is not None or args.max_updates is not None:
            raise ValueError("formal RL forbids max-conditions/max-updates overrides")
        if not args.require_save_resume:
            raise ValueError("formal RL requires strict save/resume and unseen evaluation")
        if args.probe_count not in (None, config.unseen_probe_count):
            raise ValueError(f"formal RL probe count must be {config.unseen_probe_count}")
        args.probe_count = config.unseen_probe_count
    elif args.probe_count is None:
        args.probe_count = 4


def main() -> None:
    args = parse_args()
    config = load_rl_config(args.config)
    if args.command == "run":
        raise RuntimeError(
            "Legacy group-grid training is disabled by user instruction. "
            "Use src.cli.rl_pointwise with a validated pointwise experiment config."
        )
    if args.command == "validate":
        validate_rl_inputs(config, require_files=args.check_files)
        print(f"[rl] config valid route={config.route} backbone={config.backbone}")
        return
    # A formal launch must enforce the same frozen-file contract as
    # ``validate --check-files`` before model allocation or checkpoint resume.
    validate_rl_inputs(config, require_files=True)
    if args.command == "run":
        apply_run_contract(args, config)
        validate_reward_attestation(
            config.reward_endpoint,
            model=config.reward_model,
            model_revision=config.reward_model_revision,
            reward_prompt_sha256=config.reward_prompt_sha256,
        )
    runner = DiffusionNFTRunner(config, max_conditions=getattr(args, "max_conditions", None))
    if args.command == "export":
        runner.resume(args.checkpoint)
        runner.export_teacher_bundle(args.checkpoint, args.output)
        return
    if args.resume_from:
        runner.resume(args.resume_from)
    runner.run(max_updates=args.max_updates)
    if args.require_save_resume:
        checkpoint = config.output_dir / "post-rl.pt"
        expected_state = runner.state_dict()
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        resumed = DiffusionNFTRunner(config, max_conditions=args.max_conditions)
        resumed.resume(checkpoint)
        assert_state_equivalent(expected_state, resumed.state_dict())
        resumed.accelerator.wait_for_everyone()
        grid_path = resumed.render_pre_post_probe(
            config.output_dir / "pre-rl.pt",
            checkpoint,
            count=args.probe_count,
        )
        if resumed.accelerator.is_main_process:
            report_path = config.output_dir / "RUN_REPORT.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["save_resume_equivalent"] = True
            report["pre_post_grid"] = str(grid_path)
            report["human_visualization_complete"] = False
            report_path.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
