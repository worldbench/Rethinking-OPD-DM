# Qwen-Image-Bench official judge

Vendored from dataset revision `d2493deb153b020cf169c7e3f57d15e4dd697038`
(Apache-2.0). `rethink-eval run-qjudger` launches `judge.py`. The checklist, parser,
and aggregation are unchanged. Local inference patches are:

- `seed: 42 -> 2026` to obey the project's single-seed protocol;
- one independent batched worker per visible GPU (automatic when
  `CUDA_VISIBLE_DEVICES` contains multiple devices), with deterministic shard merging;
- the default batch size is four per GPU to avoid replicating the old multi-GPU batch
  across every worker. Temperature remains zero.

Public packaging makes checklist imports work as a package or standalone script, and defers ms-swift imports until the GPU judge is constructed. Scoring, prompts, and inference parameters are unchanged.
