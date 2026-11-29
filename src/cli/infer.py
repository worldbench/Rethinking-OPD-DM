"""Generate with any published Teacher, OPD student, or reward policy."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from src.cli.resources import model_registry
from src.teacher.config import load_teacher_config
from src.teacher.generator import TeacherGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(model_registry()))
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--config", required=True, help="Teacher config matching the requested input interface")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--input", action="append", default=[], help="ordered source/reference images")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance", type=float)
    args = parser.parse_args()
    from dataclasses import replace
    spec = model_registry()[args.model]
    config = load_teacher_config(args.config)
    if spec["backbone"] != config.backbone:
        raise ValueError("Model and config backbones differ")
    if (spec["kind"] == "student" and config.input_mode == "mi2i"
            and "/ti/" in args.model):
        raise ValueError("TI students support T2I/I2I; use a TIM student for MI2I")
    # OPD cards may inherit their source Teacher's inference block. Use the
    # released student's own rollout settings rather than that inherited block.
    defaults = spec.get("opd_training") or spec.get("source_card_inference") or {}
    steps = args.steps or defaults.get("rollout_steps") or defaults.get("num_inference_steps") or 40
    guidance = args.guidance if args.guidance is not None else defaults.get("guidance_scale", 1.0)
    if steps <= 0 or guidance < 0:
        raise ValueError("steps must be positive and guidance non-negative")
    config = config.with_inference_overrides(steps=int(steps), guidance=float(guidance))
    config = replace(config, lora_rank=spec["rank"], lora_alpha=spec["alpha"])
    checkpoint = Path(args.model_root).expanduser().resolve() / spec["path"]
    card = json.loads((checkpoint / "TEACHER_CARD.json").read_text())
    inputs = [str(Path(p).expanduser().resolve()) for p in args.input]
    if config.input_mode == "t2i" and inputs:
        raise ValueError("T2I does not take input images")
    if config.input_mode == "i2i" and len(inputs) != 1:
        raise ValueError("I2I requires exactly one source image")
    if config.input_mode == "mi2i" and not 2 <= len(inputs) <= config.max_references:
        raise ValueError(f"This model interface accepts 2..{config.max_references} references")
    generator = TeacherGenerator(config, checkpoint, allow_cross_route_checkpoint=True,
                                 expected_checkpoint_route=str(card["route"]))
    generator.prepare()
    image = generator.generate({"prompt": args.prompt, "input_mode": config.input_mode,
        "source_image": inputs[0] if config.input_mode == "i2i" else None,
        "reference_images": inputs if config.input_mode == "mi2i" else [],
        "reference_roles": ["reference"] * len(inputs), "target_image": None}, seed=args.seed)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print(output)

if __name__ == "__main__":
    main()
