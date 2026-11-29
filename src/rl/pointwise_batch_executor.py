"""Fail-closed K=6 chunk execution shared by reward service and real probe."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Any, TypeVar

import torch

T = TypeVar("T")
R = TypeVar("R")

SERIAL_CHUNK_EXECUTOR_CONTRACT = "k6-serial-chunks-v1"
PIPELINED_CHUNK_EXECUTOR_CONTRACT = "k6-prefix-fp32-micro2-dual-stream-v1"


def executor_attestation(pipeline_concurrency: int) -> dict[str, Any]:
    if pipeline_concurrency not in (1, 2):
        raise ValueError("pipeline concurrency must be 1 or 2")
    return {
        "pipeline_concurrency": pipeline_concurrency,
        "chunk_executor_contract": (
            PIPELINED_CHUNK_EXECUTOR_CONTRACT
            if pipeline_concurrency == 2
            else SERIAL_CHUNK_EXECUTOR_CONTRACT
        ),
        "chunk_schedule": [[0, 1], [2]] if pipeline_concurrency == 2 else "serial",
    }


def _validate_independent_targets(items: Sequence[T]) -> None:
    tensors = [item for item in items if isinstance(item, torch.Tensor)]
    if len(tensors) != len(items):
        return
    identities = {(id(item), item.untyped_storage().data_ptr()) for item in tensors}
    if len(identities) != len(tensors) or len({value[1] for value in identities}) != len(tensors):
        raise ValueError("K=6 chunk executor requires independent target tensor storage")


def execute_k6_chunks(
    items: Sequence[T],
    *,
    microbatch_size: int,
    pipeline_concurrency: int,
    run_chunk: Callable[[int, Sequence[T]], Sequence[R]],
    prepare: Callable[[], None] | None = None,
    cuda_devices: Sequence[int] = (),
) -> list[R]:
    """Execute fixed K=6 chunks, optionally with two stream-isolated worker lanes.

    Pipeline mode is deliberately one exact recipe: three microbatch-2 chunks,
    chunks 0/1 concurrently, then chunk 2. Every lane owns one CUDA stream on
    each model-parallel device and synchronizes those streams before returning.
    """
    if len(items) != 6 or 6 % microbatch_size:
        raise ValueError("chunk executor requires K=6 and a divisor microbatch size")
    if pipeline_concurrency not in (1, 2):
        raise ValueError("pipeline concurrency must be 1 or 2")
    _validate_independent_targets(items)
    chunks = [
        (index, items[start : start + microbatch_size])
        for index, start in enumerate(range(0, 6, microbatch_size))
    ]
    if pipeline_concurrency == 1:
        values = []
        for index, chunk in chunks:
            result = list(run_chunk(index, chunk))
            if len(result) != len(chunk):
                raise RuntimeError("serial chunk result count differs")
            values.extend(result)
        return values
    if microbatch_size != 2 or len(chunks) != 3:
        raise ValueError("pipeline concurrency 2 requires exactly three microbatch-2 chunks")
    if prepare is None:
        raise ValueError("pipeline concurrency 2 requires an explicit read-only cache prepare gate")
    if cuda_devices and (not torch.cuda.is_available() or len(set(cuda_devices)) != 2):
        raise RuntimeError("dual-stream executor requires exactly two available CUDA devices")
    prepare()
    stream_lanes = [
        tuple(torch.cuda.Stream(device=device) for device in cuda_devices)
        for _lane in range(2)
    ]

    def invoke(lane: int, index: int, chunk: Sequence[T]) -> list[R]:
        with ExitStack() as stack:
            for stream in stream_lanes[lane]:
                stack.enter_context(torch.cuda.stream(stream))
            result = list(run_chunk(index, chunk))
        for stream in stream_lanes[lane]:
            stream.synchronize()
        if len(result) != len(chunk):
            raise RuntimeError("pipelined chunk result count differs")
        return result

    outputs: dict[int, list[R]] = {}
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pointwise-k6") as pool:
        first = {
            index: pool.submit(invoke, lane, index, chunk)
            for lane, (index, chunk) in enumerate(chunks[:2])
        }
        for index, future in first.items():
            try:
                outputs[index] = future.result()
            except BaseException as error:  # noqa: BLE001 -- aggregate after both lanes join.
                failures.append({"chunk_index": index, "type": type(error).__name__,
                                 "message": str(error)[:512]})
        if not failures:
            index, chunk = chunks[2]
            future = pool.submit(invoke, 0, index, chunk)
            try:
                outputs[index] = future.result()
            except BaseException as error:  # noqa: BLE001 -- fail closed after worker join.
                failures.append({"chunk_index": index, "type": type(error).__name__,
                                 "message": str(error)[:512]})
    if failures:
        outputs.clear()
        raise RuntimeError(
            "pipelined reward chunk failure: "
            + json.dumps(failures, sort_keys=True, ensure_ascii=True)
        ) from None
    return [value for index in range(3) for value in outputs[index]]
