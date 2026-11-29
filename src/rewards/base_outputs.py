"""Frozen base-policy output manifests used to fit E5 reward normalization."""
from __future__ import annotations
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import yaml
from src.data.manifest import file_sha256
from src.rl.e5_config import resolve_archived_checkpoint
from src.teacher.config import TeacherConfig, load_teacher_config

def _persistent(path: Path, label: str) -> None:
    if not str(path):
        raise ValueError(f'{label} path is required')

def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

@dataclass(frozen=True)
class E5BaseOutputConfig:
    path: Path
    raw: Mapping[str, Any]
    experiment: str
    run_id: str
    seed: int
    rows: int
    logical_route: str
    data_package: Path
    teacher_config_path: Path
    teacher_config: TeacherConfig
    initialization_archive: Path
    resolved_checkpoint: Path
    allow_cross_route_checkpoint: bool
    expected_checkpoint_route: str | None
    output_dir: Path
    output_manifest: Path
    expected_world_size: int

    @property
    def config_sha256(self) -> str:
        return _canonical_sha256(self.raw)

def load_e5_base_output_config(path: str | Path, *, require_files: bool=False) -> E5BaseOutputConfig:
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding='utf-8')) or {}
    if not isinstance(raw, Mapping):
        raise TypeError('E5 base-output config must be a mapping')
    experiment = str(raw.get('experiment', '')).upper()
    if experiment not in {'E5-A', 'E5-B'}:
        raise ValueError('base-output experiment must be E5-A or E5-B')
    run_id = str(raw.get('run_id', ''))
    if not run_id:
        raise ValueError('base-output config requires run_id')
    seed = int(raw.get('seed', 0))
    rows = int(raw.get('rows', 0))
    route = str(raw.get('logical_route', '')).upper()
    if seed != 2026 or rows != 10000:
        raise ValueError('E5 normalization outputs require seed=2026 and exactly 10k rows')
    if route not in {'T2I-GENERAL', 'I2I-GENERAL'}:
        raise ValueError('E5 normalization outputs require a General T2I/I2I logical route')
    if experiment == 'E5-A' and route != 'T2I-GENERAL':
        raise ValueError('E5-A normalization uses only General-T2I')
    package = Path(str(raw.get('data_package', '')))
    archive = Path(str(raw.get('initialization_archive', '')))
    output_dir = Path(str(raw.get('output_dir', '')))
    output_manifest = Path(str(raw.get('output_manifest', '')))
    for (value, label) in ((package, 'data package'), (archive, 'initialization archive'), (output_dir, 'base-output directory'), (output_manifest, 'base-output manifest')):
        _persistent(value, label)
    teacher_path = Path(str(raw.get('teacher_config', '')))
    if not teacher_path.is_absolute():
        teacher_path = Path(__file__).resolve().parents[2] / teacher_path
    teacher_path = teacher_path.resolve()
    teacher = load_teacher_config(teacher_path)
    if teacher.backbone != 'sd35':
        raise ValueError('E5 base outputs require SD3.5-M')
    expected_generator_route = 'T2I-GENERAL' if route == 'T2I-GENERAL' else 'I2I-GLOBAL'
    if teacher.route != expected_generator_route:
        raise ValueError('base-output teacher config differs from its generation route')
    cross_route = bool(raw.get('allow_cross_route_checkpoint', False))
    expected_checkpoint_route = str(raw.get('expected_checkpoint_route', '')).upper() or None
    needs_cross_route = experiment == 'E5-B' and route == 'T2I-GENERAL'
    if needs_cross_route:
        if not cross_route or expected_checkpoint_route != 'I2I-GLOBAL':
            raise ValueError('E5-B T2I base outputs require explicit I2I-GLOBAL cross-route loading')
    elif cross_route or expected_checkpoint_route:
        raise ValueError('same-route base-output generation cannot enable cross-route loading')
    checkpoint = resolve_archived_checkpoint(archive, expected_backbone='sd35', expected_route='T2I-GENERAL' if experiment == 'E5-A' else 'I2I-GLOBAL', require_files=require_files)
    world_size = int(raw.get('expected_world_size', 0))
    if world_size <= 0:
        raise ValueError('base-output expected_world_size must be positive')
    if require_files and (not package.is_file()):
        raise FileNotFoundError(package)
    return E5BaseOutputConfig(path=config_path, raw=raw, experiment=experiment, run_id=run_id, seed=seed, rows=rows, logical_route=route, data_package=package, teacher_config_path=teacher_path, teacher_config=teacher, initialization_archive=archive, resolved_checkpoint=checkpoint, allow_cross_route_checkpoint=cross_route, expected_checkpoint_route=expected_checkpoint_route, output_dir=output_dir, output_manifest=output_manifest, expected_world_size=world_size)

def _load_route_rows(config: E5BaseOutputConfig) -> list[dict[str, Any]]:
    package = json.loads(config.data_package.read_text(encoding='utf-8'))
    if package.get('format') != 'rethinkopd-e5-train-10k-v1' or package.get('split') != 'train' or int(package.get('seed', 0)) != config.seed or (int(package.get('sample_count_per_route', 0)) != config.rows):
        raise ValueError('E5 base-output data package differs from the fixed train-only contract')
    values = package.get('routes', {}).get(config.logical_route)
    if not isinstance(values, list) or len(values) != config.rows:
        raise ValueError('E5 base-output route must contain exactly 10k rows')
    rows = [dict(row) for row in values]
    ids = [str(row.get('sample_id', '')) for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError('E5 base-output sample IDs must be non-empty and unique')
    if any((str(row.get('split', 'train')).lower() != 'train' for row in rows)):
        raise ValueError('E5 reward normalization cannot consume test rows')
    return rows

def _contract_payload(config: E5BaseOutputConfig) -> dict[str, Any]:
    return {'version': 1, 'run_id': config.run_id, 'experiment': config.experiment, 'role': 'base_policy_outputs_for_train_only_reward_normalization', 'logical_route': config.logical_route, 'rows': config.rows, 'seed': config.seed, 'data_package': str(config.data_package), 'data_package_sha256': file_sha256(config.data_package), 'initialization_archive': str(config.initialization_archive), 'resolved_checkpoint': str(config.resolved_checkpoint), 'teacher_config': str(config.teacher_config_path), 'teacher_config_sha256': config.teacher_config.sha256, 'allow_cross_route_checkpoint': config.allow_cross_route_checkpoint, 'expected_checkpoint_route': config.expected_checkpoint_route, 'expected_world_size': config.expected_world_size, 'output_manifest': str(config.output_manifest)}

def prepare_base_output_directory(config: E5BaseOutputConfig, *, resume: bool) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    contracts = {'resolved_config.yaml': yaml.safe_dump(dict(config.raw), sort_keys=True), 'SELECTION_CONTRACT.json': json.dumps(_contract_payload(config), indent=2, sort_keys=True) + '\n', 'CHECKPOINT_CARD.json': json.dumps({'version': 1, 'role': 'frozen_base_policy_for_reward_normalization', 'initialization_archive': str(config.initialization_archive), 'resolved_checkpoint': str(config.resolved_checkpoint), 'teacher_config': str(config.teacher_config_path), 'logical_route': config.logical_route, 'seed': config.seed}, indent=2, sort_keys=True) + '\n'}
    known = set(contracts) | {'images', 'shards', 'LIFECYCLE.jsonl', 'RUN_COMPLETE.json'}
    if not resume and any(config.output_dir.iterdir()):
        raise FileExistsError(f'fresh base-output directory is not empty: {config.output_dir}')
    if resume and any((not (config.output_dir / name).is_file() for name in contracts)):
        raise FileNotFoundError('E5 base-output resume lacks frozen contracts')
    if resume and any((path.name not in known for path in config.output_dir.iterdir())):
        raise ValueError('E5 base-output resume directory contains an unknown artifact')
    for (name, text) in contracts.items():
        path = config.output_dir / name
        if path.exists() and path.read_text(encoding='utf-8') != text:
            raise ValueError(f'E5 base-output resume contract changed: {path}')
        if not path.exists():
            path.write_text(text, encoding='utf-8')
    (config.output_dir / 'images').mkdir(exist_ok=True)
    (config.output_dir / 'shards').mkdir(exist_ok=True)

def _read_shard_prefix(path: Path, expected_indices: list[int]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    indices = [int(row.get('source_index', -1)) for row in rows]
    if indices != expected_indices[:len(rows)]:
        raise ValueError(f'base-output shard is not a deterministic prefix: {path}')
    for row in rows:
        image = Path(str(row.get('output_image', '')))
        if row.get('split') != 'train' or not image.is_file():
            raise ValueError(f'base-output shard has a missing/non-train artifact: {path}')
    return rows

def generate_base_output_shard(config: E5BaseOutputConfig, *, rank: int, world_size: int) -> Path:
    if world_size != config.expected_world_size or not 0 <= rank < world_size:
        raise ValueError('live base-output world size/rank differs from its config')
    rows = _load_route_rows(config)
    indices = list(range(rank, config.rows, world_size))
    shard = config.output_dir / 'shards' / f'rank-{rank:03d}.jsonl'
    existing = _read_shard_prefix(shard, indices)
    if len(existing) == len(indices):
        return shard
    from src.teacher.generator import TeacherGenerator
    generator = TeacherGenerator(config.teacher_config, config.resolved_checkpoint, allow_cross_route_checkpoint=config.allow_cross_route_checkpoint, expected_checkpoint_route=config.expected_checkpoint_route)
    generator.prepare()
    mode_route = config.teacher_config.route
    with shard.open('a', encoding='utf-8') as handle:
        for source_index in indices[len(existing):]:
            source = rows[source_index]
            runtime = dict(source)
            runtime['route'] = mode_route
            generated = generator.generate(runtime, seed=config.seed + source_index)
            image_path = config.output_dir / 'images' / f'{source_index:05d}.png'
            partial = image_path.with_name(f'.{image_path.name}.partial-{os.getpid()}')
            generated.save(partial, format='PNG')
            generated.close()
            os.replace(partial, image_path)
            record = {'split': 'train', 'route': config.logical_route, 'source_route': str(source.get('source_route', source.get('route', ''))).upper(), 'sample_id': str(source['sample_id']), 'source_index': source_index, 'prompt': str(source['prompt']), 'source_image': source.get('source_image'), 'output_image': str(image_path), 'generation_seed': config.seed + source_index, 'initialization_archive': str(config.initialization_archive), 'resolved_checkpoint': str(config.resolved_checkpoint), 'policy_role': 'base_policy_for_reward_normalization'}
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
    return shard

def finalize_base_outputs(config: E5BaseOutputConfig) -> dict[str, Any]:
    rows = []
    for rank in range(config.expected_world_size):
        indices = list(range(rank, config.rows, config.expected_world_size))
        shard = config.output_dir / 'shards' / f'rank-{rank:03d}.jsonl'
        rows.extend(_read_shard_prefix(shard, indices))
    rows.sort(key=lambda row: int(row['source_index']))
    if [int(row['source_index']) for row in rows] != list(range(config.rows)):
        raise ValueError('E5 base-output shards do not cover the exact 10k prefix')
    config.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    if config.output_manifest.exists():
        existing = [json.loads(line) for line in config.output_manifest.read_text(encoding='utf-8').splitlines() if line]
        if existing != rows:
            raise ValueError('existing E5 base-output manifest differs from frozen shards')
    else:
        partial = config.output_manifest.with_name(f'.{config.output_manifest.name}.partial-{os.getpid()}')
        with partial.open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        os.replace(partial, config.output_manifest)
    completion = {'version': 1, 'status': 'complete', 'run_id': config.run_id, 'experiment': config.experiment, 'role': 'base_policy_outputs_for_train_only_reward_normalization', 'logical_route': config.logical_route, 'rows': len(rows), 'seed': config.seed, 'output_manifest': str(config.output_manifest), 'output_manifest_sha256': file_sha256(config.output_manifest), 'initialization_archive': str(config.initialization_archive), 'resolved_checkpoint': str(config.resolved_checkpoint)}
    path = config.output_dir / 'RUN_COMPLETE.json'
    text = json.dumps(completion, indent=2, sort_keys=True) + '\n'
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise ValueError('base-output completion marker changed')
    if not path.exists():
        path.write_text(text, encoding='utf-8')
    return completion
