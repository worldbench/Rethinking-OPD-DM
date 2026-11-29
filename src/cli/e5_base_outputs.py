"""Validate or generate E5 train-only base-policy normalization outputs."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.rewards.base_outputs import (
    finalize_base_outputs,
    generate_base_output_shard,
    load_e5_base_output_config,
    prepare_base_output_directory,
)


def _mark_shard_complete(config, *, rank: int, world_size: int, shard: Path) -> None:
    """Publish completion only after the rank has closed its durable shard."""

    expected_rows = len(range(rank, config.rows, world_size))
    with shard.open(encoding="utf-8") as handle:
        actual_rows = sum(1 for _ in handle)
    if actual_rows != expected_rows:
        raise ValueError(f"base-output rank {rank} has {actual_rows}/{expected_rows} rows")
    marker = config.output_dir / "shards" / f"rank-{rank:03d}.done.json"
    value = {
        "version": 1,
        "rank": rank,
        "world_size": world_size,
        "rows": expected_rows,
        "shard": str(shard),
    }
    text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if marker.exists():
        if marker.read_text(encoding="utf-8") != text:
            raise ValueError(f"base-output rank completion changed: {marker}")
        return
    partial = marker.with_name(f".{marker.name}.partial-{os.getpid()}")
    with partial.open("x", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, marker)


def _wait_for_complete_shards(
    config, *, world_size: int, timeout_seconds: float = 4 * 3600, poll_seconds: float = 15
) -> None:
    """Wait on durable files, not NCCL, because route costs differ by rank."""

    deadline = time.monotonic() + timeout_seconds
    pending = set(range(world_size))
    while pending:
        for rank in tuple(pending):
            marker = config.output_dir / "shards" / f"rank-{rank:03d}.done.json"
            if not marker.is_file():
                continue
            expected = {
                "version": 1,
                "rank": rank,
                "world_size": world_size,
                "rows": len(range(rank, config.rows, world_size)),
                "shard": str(config.output_dir / "shards" / f"rank-{rank:03d}.jsonl"),
            }
            if json.loads(marker.read_text(encoding="utf-8")) != expected:
                raise ValueError(f"invalid base-output rank completion: {marker}")
            pending.remove(rank)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"base-output ranks did not finish: {sorted(pending)}")
            time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--config", required=True)
    validate.add_argument("--check-files", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_e5_base_output_config(
        args.config, require_files=args.command == "run" or args.check_files
    )
    if args.command == "validate":
        print(f"[E5 normalization] valid {config.run_id}: {config.logical_route} {config.rows}")
        return

    from accelerate import Accelerator

    accelerator = Accelerator()
    if accelerator.num_processes != config.expected_world_size:
        raise ValueError("live world size differs from E5 base-output config")
    if accelerator.is_main_process:
        prepare_base_output_directory(config, resume=args.resume)
        lifecycle = config.output_dir / "LIFECYCLE.jsonl"
        with lifecycle.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "event": "resume" if args.resume else "start",
                        "run_id": config.run_id,
                        "seed": config.seed,
                        "rows": config.rows,
                        "logical_route": config.logical_route,
                        "initialization_archive": str(config.initialization_archive),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    accelerator.wait_for_everyone()
    shard = generate_base_output_shard(
        config,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
    )
    _mark_shard_complete(
        config, rank=accelerator.process_index, world_size=accelerator.num_processes,
        shard=shard,
    )
    if accelerator.is_main_process:
        _wait_for_complete_shards(config, world_size=accelerator.num_processes)
        completion = finalize_base_outputs(config)
        with (config.output_dir / "LIFECYCLE.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "complete", **completion}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
