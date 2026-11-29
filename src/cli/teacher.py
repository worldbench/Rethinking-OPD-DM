"""Command line interface for the 22 task-specialist teacher runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.teacher.config import load_teacher_config
from src.teacher.trainer import TeacherTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RethinkOPD task-specialist teachers")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate one teacher config")
    validate.add_argument("--config", required=True)
    validate.add_argument("--check-files", action="store_true")
    train = subparsers.add_parser("train", help="run teacher LoRA SFT")
    train.add_argument("--config", required=True)
    train.add_argument("--max-train-steps", type=int)
    train.add_argument("--resolution", type=int)
    train.add_argument("--output-dir")
    train.add_argument("--load-weights")
    train.add_argument("--resume-from")
    train.add_argument("--allow-code-change-resume", action="store_true")
    train.add_argument("--stop-after-step", type=int)
    train.add_argument("--init-only", action="store_true")
    resume_probe = subparsers.add_parser(
        "resume-probe",
        help="strictly resume a formal checkpoint, then run in an isolated output",
    )
    resume_probe.add_argument("--config", required=True)
    resume_probe.add_argument("--checkpoint", required=True)
    resume_probe.add_argument("--output-dir", required=True)
    resume_probe.add_argument("--stop-after-step", required=True, type=int)
    resume_probe.add_argument("--allow-code-change-resume", action="store_true")
    generate = subparsers.add_parser("generate", help="generate a checkpoint-bound image map")
    generate.add_argument("--config", required=True)
    generate.add_argument("--checkpoint", required=True)
    generate.add_argument("--manifest", required=True)
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--system-id", required=True)
    generate.add_argument("--max-samples", type=int)
    generate.add_argument("--index-output")
    generate.add_argument("--allow-cross-route-checkpoint", action="store_true")
    generate.add_argument("--steps", type=int)
    generate.add_argument("--guidance", type=float)
    generate_base = subparsers.add_parser(
        "generate-base", help="generate from an original T2I base"
    )
    generate_base.add_argument("--config", required=True)
    generate_base.add_argument("--manifest", required=True)
    generate_base.add_argument("--output-dir", required=True)
    generate_base.add_argument("--system-id", required=True)
    generate_base.add_argument("--max-samples", type=int)
    generate_base.add_argument("--index-output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_teacher_config(args.config)
    if args.command in {"generate", "generate-base"}:
        config = config.with_inference_overrides(steps=getattr(args, "steps", None), guidance=getattr(args, "guidance", None))
        from eval.artifacts import index_generation_inputs
        from src.data.manifest import load_records
        from src.teacher.generator import generate_manifest

        image_map = generate_manifest(
            config,
            args.checkpoint if args.command == "generate" else None,
            args.manifest,
            args.output_dir,
            system_id=args.system_id,
            max_samples=args.max_samples,
            allow_cross_route_checkpoint=(
                args.allow_cross_route_checkpoint if args.command == "generate" else False
            ),
        )
        print(f"[teacher] generated image map: {image_map}", flush=True)
        if args.index_output:
            indexed = index_generation_inputs(
                args.manifest,
                load_records(image_map),
                args.index_output,
                checkpoint_hashes={},
                config_hashes={},
            )
            print(f"[teacher] indexed {len(indexed)} generations", flush=True)
        return
    if args.command == "validate":
        TeacherTrainer(config).validate_inputs(require_files=args.check_files)
        print(
            f"[teacher] config valid route={config.route} backbone={config.backbone} "
            f"sha256={config.sha256}",
            flush=True,
        )
        return
    if args.command == "resume-probe":
        trainer = TeacherTrainer(config)
        trainer.prepare(write_run_contract=False)
        trainer.resume(
            args.checkpoint,
            allow_code_change=args.allow_code_change_resume,
            write_run_contract=False,
        )
        trainer.redirect_strict_resume_probe(args.output_dir)
        trainer.run(stop_after_step=args.stop_after_step)
        return
    config = config.with_runtime_overrides(
        max_train_steps=args.max_train_steps,
        resolution=args.resolution,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    trainer = TeacherTrainer(config)
    trainer.prepare()
    if args.load_weights and args.resume_from:
        raise ValueError("--load-weights and --resume-from are mutually exclusive")
    if args.load_weights:
        trainer.load_weights(args.load_weights)
    elif args.resume_from:
        trainer.resume(
            args.resume_from,
            allow_code_change=args.allow_code_change_resume,
        )
    else:
        trainer.load_parent_weights()
    if args.init_only:
        print(
            f"[teacher] init passed route={config.route} backbone={config.backbone}",
            flush=True,
        )
        return
    trainer.run(stop_after_step=args.stop_after_step)


if __name__ == "__main__":
    main()
