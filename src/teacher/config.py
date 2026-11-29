"""Configuration contract for task-specialist teacher LoRA training."""
from __future__ import annotations
from src.public_paths import expand_environment
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml
from src.data.schema import ROUTE_INPUT_MODE, TRAINABLE_ROUTES
SEED = 2026
BACKBONES = ('sd35', 'zimage')
PARENT_INPUT_MODES = {'GENERAL-I2I': 'i2i', 'GENERAL-MI2I': 'mi2i'}
RELEASE_CONTRACTS = ('train100k_v1', 'specialist_full_v2', 'public_3k_v1')

def specialist_checkpoint_steps(max_train_steps: int) -> tuple[int, int, int]:
    """Return the three evenly spaced saves before a specialist's final endpoint."""
    if max_train_steps < 4:
        raise ValueError('Specialist training needs at least four optimizer steps')
    steps = tuple((max_train_steps * index // 4 for index in (1, 2, 3)))
    if len(set(steps)) != 3:
        raise ValueError('Specialist checkpoint steps must be distinct')
    return steps

def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

def config_sha256(raw: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(raw).encode()).hexdigest()

@dataclass(frozen=True)
class DatasetSource:
    route: str
    dataset_dir: Path

@dataclass(frozen=True)
class ExternalEditSource:
    """One immutable JSON + indexed-tar edit corpus.

    The image bytes stay in their original HDFS/BN tar files.  ``tar_index`` is
    the existing O(1) member index documented by maskedit/DATA.md.
    """
    name: str
    json_pattern: str
    tar_index: Path
    rows: int
    route_ledger: Path | None = None
    allowed_routes: tuple[str, ...] = ()
    source_revision: str = ''
    locator_manifest_sha256: str = ''

@dataclass(frozen=True)
class ExternalParquetEditSource:
    """One audited I2I corpus stored as embedded-image Parquet shards."""
    name: str
    parquet_root: Path
    audit_index: Path
    rows: int
    route_ledger: Path | None = None
    allowed_routes: tuple[str, ...] = ()
    source_revision: str = ''
    locator_manifest_sha256: str = ''

@dataclass(frozen=True)
class ExternalMultiSource:
    """One immutable multi-image JSON corpus backed by an indexed tar."""
    name: str
    json_pattern: str
    tar_index: Path
    rows: int
    route_ledger: Path | None = None
    allowed_routes: tuple[str, ...] = ()
    source_revision: str = ''
    locator_manifest_sha256: str = ''

@dataclass(frozen=True)
class ExternalParquetMultiSource:
    """One audited multi-image corpus stored as embedded-image Parquet shards."""
    name: str
    parquet_root: Path
    audit_index: Path
    rows: int
    route_ledger: Path | None = None
    allowed_routes: tuple[str, ...] = ()
    source_revision: str = ''
    locator_manifest_sha256: str = ''

@dataclass(frozen=True)
class TeacherConfig:
    path: Path
    raw: Mapping[str, Any]
    sha256: str
    route: str
    input_mode: str
    backbone: str
    pretrained_model: str
    pretrained_revision: str
    dataset_dir: Path
    dataset_sources: tuple[DatasetSource, ...]
    external_edit_sources: tuple[ExternalEditSource, ...]
    external_parquet_edit_sources: tuple[ExternalParquetEditSource, ...]
    external_multi_sources: tuple[ExternalMultiSource, ...]
    external_parquet_multi_sources: tuple[ExternalParquetMultiSource, ...]
    parent_checkpoint: Path | None
    output_dir: Path
    seed: int
    resolution: int
    train_rows: int
    num_train_epochs: int
    expected_world_size: int
    micro_batch_size: int
    formal_epoch_contract: bool
    max_train_steps: int
    save_steps: int
    checkpoint_steps: tuple[int, ...]
    learning_rate: float
    weight_decay: float
    lr_scheduler: str
    lr_warmup_steps: int
    gradient_accumulation_steps: int
    gradient_clip: float
    mixed_precision: str
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: tuple[str, ...]
    gradient_checkpointing: bool
    load_t5: bool
    max_sequence_length: int
    weighting_scheme: str
    precondition_outputs: bool
    logit_mean: float
    logit_std: float
    mode_scale: float
    condition_strategy: str
    max_references: int
    inference_resolution: int
    inference_steps: int
    inference_guidance_scale: float
    inference_cfg_normalization: bool
    require_persistent_paths: bool
    release_contract: str

    def with_runtime_overrides(self, *, max_train_steps: int | None=None, resolution: int | None=None, output_dir: str | Path | None=None) -> TeacherConfig:
        raw = dict(self.raw)
        raw['training'] = dict(raw['training'])
        if max_train_steps is not None:
            raw['training']['max_train_steps'] = int(max_train_steps)
            raw['training']['formal_epoch_contract'] = False
            raw['training'].pop('checkpoint_steps', None)
            raw['training']['lr_warmup_steps'] = min(int(raw['training'].get('lr_warmup_steps', 0)), max(0, int(max_train_steps) - 1))
        if resolution is not None:
            raw['training']['resolution'] = int(resolution)
        if output_dir is not None:
            raw['output_dir'] = str(output_dir)
        return _parse_config(self.path, raw)

    def should_save_intermediate(self, global_step: int) -> bool:
        """Return whether this step is a non-final recovery/maturity checkpoint."""
        if global_step <= 0 or global_step >= self.max_train_steps:
            return False
        if self.checkpoint_steps:
            return global_step in self.checkpoint_steps
        return global_step % self.save_steps == 0

    def with_inference_overrides(self, *, steps=None, guidance=None):
        from copy import deepcopy
        from dataclasses import replace
        from math import isfinite

        # Students use CFG=1 even though the Teacher training recipe requires
        # guidance >1. Update only the sampling fields and their cache binding.
        raw = deepcopy(dict(self.raw))
        raw['inference'] = dict(raw.get('inference') or {})
        sampling_steps = self.inference_steps if steps is None else int(steps)
        sampling_guidance = self.inference_guidance_scale if guidance is None else float(guidance)
        if sampling_steps <= 0 or not isfinite(sampling_guidance) or sampling_guidance < 0:
            raise ValueError('Inference steps must be positive and guidance finite and non-negative')
        raw['inference']['num_inference_steps'] = sampling_steps
        raw['inference']['guidance_scale'] = sampling_guidance
        normalized = json.loads(_canonical_json(raw))
        return replace(self, raw=normalized, sha256=config_sha256(normalized),
                       inference_steps=sampling_steps,
                       inference_guidance_scale=sampling_guidance)

def load_teacher_config(path: str | Path) -> TeacherConfig:
    config_path = Path(path).expanduser().resolve()
    raw = expand_environment(yaml.safe_load(config_path.read_text(encoding='utf-8')) or {})
    if not isinstance(raw, Mapping):
        raise TypeError(f'Teacher config must be a mapping: {config_path}')
    return _parse_config(config_path, raw)

def _route_binding(source: Mapping[str, Any], *, route: str, label: str, index: int, release_contract: str) -> tuple[Path | None, tuple[str, ...], str, str]:
    ledger_text = str(source.get('route_ledger', '')).strip()
    allowed = tuple((str(value).upper() for value in source.get('allowed_routes') or ()))
    revision = str(source.get('source_revision', '')).strip()
    locator_hash = str(source.get('locator_manifest_sha256', '')).strip()
    values_present = bool(ledger_text or allowed or revision or locator_hash)
    if release_contract == 'train100k_v1':
        if values_present:
            raise ValueError(f'{label}[{index}] route binding requires specialist_full_v2')
        return (None, (), '', '')
    if not all((ledger_text, allowed, revision, locator_hash)):
        raise ValueError(f'{label}[{index}] specialist_full_v2 requires route_ledger/allowed_routes/source_revision/locator_manifest_sha256')
    if route not in allowed or any((value not in TRAINABLE_ROUTES for value in allowed)):
        raise ValueError(f'{label}[{index}] allowed_routes must contain only config route {route}')
    if len(locator_hash) != 64:
        raise ValueError(f'{label}[{index}] locator_manifest_sha256 must be SHA-256')
    return (Path(ledger_text).expanduser(), allowed, revision, locator_hash)

def _parse_config(path: Path, raw: Mapping[str, Any]) -> TeacherConfig:
    route = str(raw.get('route', '')).upper()
    backbone = str(raw.get('backbone', '')).lower()
    seed = int(raw.get('seed', 0))
    training = raw.get('training') or {}
    lora = raw.get('lora') or {}
    conditioning = raw.get('conditioning') or {}
    inference = raw.get('inference') or {}
    release_contract = str(raw.get('release_contract', 'train100k_v1')).lower()
    if release_contract not in RELEASE_CONTRACTS:
        raise ValueError(f'release_contract must be one of {RELEASE_CONTRACTS}')
    if release_contract == 'specialist_full_v2' and route not in TRAINABLE_ROUTES:
        raise ValueError('specialist_full_v2 is only valid for task-specialist routes')
    if route not in TRAINABLE_ROUTES and route not in PARENT_INPUT_MODES:
        raise ValueError(f'route must be one of the 11 trainable routes or a registered general parent, got {route!r}')
    if backbone not in BACKBONES:
        raise ValueError(f'backbone must be one of {BACKBONES}, got {backbone!r}')
    if seed != SEED:
        raise ValueError(f'Teacher training seed is immutable and must be {SEED}')
    pretrained_model = str(raw.get('pretrained_model', '')).strip()
    if not pretrained_model:
        raise ValueError('pretrained_model is required')
    if backbone == 'zimage' and 'turbo' in pretrained_model.lower():
        raise ValueError('Z-Image teacher SFT requires the original non-Turbo base; Z-Image-Turbo is step-distilled and is forbidden')
    input_mode = ROUTE_INPUT_MODE.get(route, PARENT_INPUT_MODES.get(route))
    raw_sources = raw.get('datasets')
    raw_external_sources = raw.get('external_edit_datasets')
    raw_external_parquet_edit_sources = raw.get('external_edit_parquet_datasets')
    raw_external_multi_sources = raw.get('external_multi_datasets')
    raw_external_parquet_multi_sources = raw.get('external_multi_parquet_datasets')
    has_edit_external = any((value is not None for value in (raw_external_sources, raw_external_parquet_edit_sources)))
    has_multi_external = any((value is not None for value in (raw_external_multi_sources, raw_external_parquet_multi_sources)))
    if has_edit_external and has_multi_external:
        raise ValueError('external_edit_datasets and multi-image external datasets are mutually exclusive')
    if raw_sources is not None and has_edit_external:
        raise ValueError('datasets and external edit datasets are mutually exclusive')
    external_sources: list[ExternalEditSource] = []
    if raw_external_sources is not None:
        if route != 'GENERAL-I2I' and release_contract != 'specialist_full_v2':
            raise ValueError('external_edit_datasets are only valid for GENERAL-I2I refinement')
        if input_mode != 'i2i':
            raise ValueError('external_edit_datasets require an I2I route')
        if not isinstance(raw_external_sources, list) or not raw_external_sources:
            raise ValueError('external_edit_datasets must be a non-empty list')
        for (index, source) in enumerate(raw_external_sources):
            if not isinstance(source, Mapping):
                raise TypeError(f'external_edit_datasets[{index}] must be a mapping')
            name = str(source.get('name', '')).strip()
            json_pattern = str(source.get('json_pattern', '')).strip()
            tar_index = str(source.get('tar_index', '')).strip()
            rows = int(source.get('rows', 0))
            if not name or not json_pattern or (not tar_index) or (rows <= 0):
                raise ValueError(f'external_edit_datasets[{index}] requires name/json_pattern/tar_index/positive rows')
            binding = _route_binding(source, route=route, label='external_edit_datasets', index=index, release_contract=release_contract)
            external_sources.append(ExternalEditSource(name=name, json_pattern=json_pattern, tar_index=Path(tar_index).expanduser(), rows=rows, route_ledger=binding[0], allowed_routes=binding[1], source_revision=binding[2], locator_manifest_sha256=binding[3]))
        if len({source.name for source in external_sources}) != len(external_sources):
            raise ValueError('external_edit_datasets contains duplicate names')
    external_parquet_edit_sources: list[ExternalParquetEditSource] = []
    if raw_external_parquet_edit_sources is not None:
        if route != 'GENERAL-I2I' and release_contract != 'specialist_full_v2':
            raise ValueError('external_edit_parquet_datasets are only valid for GENERAL-I2I refinement')
        if input_mode != 'i2i':
            raise ValueError('external_edit_parquet_datasets require an I2I route')
        if not isinstance(raw_external_parquet_edit_sources, list) or not raw_external_parquet_edit_sources:
            raise ValueError('external_edit_parquet_datasets must be a non-empty list')
        for (index, source) in enumerate(raw_external_parquet_edit_sources):
            if not isinstance(source, Mapping):
                raise TypeError(f'external_edit_parquet_datasets[{index}] must be a mapping')
            name = str(source.get('name', '')).strip()
            parquet_root = str(source.get('parquet_root', '')).strip()
            audit_index = str(source.get('audit_index', '')).strip()
            rows = int(source.get('rows', 0))
            if not name or not parquet_root or (not audit_index) or (rows <= 0):
                raise ValueError(f'external_edit_parquet_datasets[{index}] requires name/parquet_root/audit_index/positive rows')
            binding = _route_binding(source, route=route, label='external_edit_parquet_datasets', index=index, release_contract=release_contract)
            external_parquet_edit_sources.append(ExternalParquetEditSource(name=name, parquet_root=Path(parquet_root).expanduser(), audit_index=Path(audit_index).expanduser(), rows=rows, route_ledger=binding[0], allowed_routes=binding[1], source_revision=binding[2], locator_manifest_sha256=binding[3]))
        if len({source.name for source in external_parquet_edit_sources}) != len(external_parquet_edit_sources):
            raise ValueError('external_edit_parquet_datasets contains duplicate names')
    all_edit_names = [source.name for source in external_sources] + [source.name for source in external_parquet_edit_sources]
    if len(set(all_edit_names)) != len(all_edit_names):
        raise ValueError('edit external datasets contain duplicate names')
    external_multi_sources: list[ExternalMultiSource] = []
    if raw_external_multi_sources is not None:
        if route != 'GENERAL-MI2I' and release_contract != 'specialist_full_v2':
            raise ValueError('external_multi_datasets are only valid for GENERAL-MI2I refinement')
        if input_mode != 'mi2i':
            raise ValueError('external_multi_datasets require an MI2I route')
        if raw_sources is None and release_contract == 'train100k_v1':
            raise ValueError('external_multi_datasets must be mixed with frozen MI2I datasets')
        if not isinstance(raw_external_multi_sources, list) or not raw_external_multi_sources:
            raise ValueError('external_multi_datasets must be a non-empty list')
        for (index, source) in enumerate(raw_external_multi_sources):
            if not isinstance(source, Mapping):
                raise TypeError(f'external_multi_datasets[{index}] must be a mapping')
            name = str(source.get('name', '')).strip()
            json_pattern = str(source.get('json_pattern', '')).strip()
            tar_index = str(source.get('tar_index', '')).strip()
            rows = int(source.get('rows', 0))
            if not name or not json_pattern or (not tar_index) or (rows <= 0):
                raise ValueError(f'external_multi_datasets[{index}] requires name/json_pattern/tar_index/positive rows')
            binding = _route_binding(source, route=route, label='external_multi_datasets', index=index, release_contract=release_contract)
            external_multi_sources.append(ExternalMultiSource(name=name, json_pattern=json_pattern, tar_index=Path(tar_index).expanduser(), rows=rows, route_ledger=binding[0], allowed_routes=binding[1], source_revision=binding[2], locator_manifest_sha256=binding[3]))
        if len({source.name for source in external_multi_sources}) != len(external_multi_sources):
            raise ValueError('external_multi_datasets contains duplicate names')
    external_parquet_multi_sources: list[ExternalParquetMultiSource] = []
    if raw_external_parquet_multi_sources is not None:
        if route != 'GENERAL-MI2I' and release_contract != 'specialist_full_v2':
            raise ValueError('external_multi_parquet_datasets are only valid for GENERAL-MI2I refinement')
        if input_mode != 'mi2i':
            raise ValueError('external_multi_parquet_datasets require an MI2I route')
        if raw_sources is None and release_contract == 'train100k_v1':
            raise ValueError('external_multi_parquet_datasets must be mixed with frozen MI2I datasets')
        if not isinstance(raw_external_parquet_multi_sources, list) or not raw_external_parquet_multi_sources:
            raise ValueError('external_multi_parquet_datasets must be a non-empty list')
        for (index, source) in enumerate(raw_external_parquet_multi_sources):
            if not isinstance(source, Mapping):
                raise TypeError(f'external_multi_parquet_datasets[{index}] must be a mapping')
            name = str(source.get('name', '')).strip()
            parquet_root = str(source.get('parquet_root', '')).strip()
            audit_index = str(source.get('audit_index', '')).strip()
            rows = int(source.get('rows', 0))
            if not name or not parquet_root or (not audit_index) or (rows <= 0):
                raise ValueError(f'external_multi_parquet_datasets[{index}] requires name/parquet_root/audit_index/positive rows')
            binding = _route_binding(source, route=route, label='external_multi_parquet_datasets', index=index, release_contract=release_contract)
            external_parquet_multi_sources.append(ExternalParquetMultiSource(name=name, parquet_root=Path(parquet_root).expanduser(), audit_index=Path(audit_index).expanduser(), rows=rows, route_ledger=binding[0], allowed_routes=binding[1], source_revision=binding[2], locator_manifest_sha256=binding[3]))
        if len({source.name for source in external_parquet_multi_sources}) != len(external_parquet_multi_sources):
            raise ValueError('external_multi_parquet_datasets contains duplicate names')
    all_multi_names = [source.name for source in external_multi_sources] + [source.name for source in external_parquet_multi_sources]
    if len(set(all_multi_names)) != len(all_multi_names):
        raise ValueError('multi-image external datasets contain duplicate names')
    sources: list[DatasetSource] = []
    if raw_external_sources is not None:
        dataset_dir = Path(external_sources[0].json_pattern).parent
    elif raw_external_parquet_edit_sources is not None:
        dataset_dir = external_parquet_edit_sources[0].parquet_root
    elif (external_multi_sources or external_parquet_multi_sources) and raw_sources is None:
        dataset_dir = Path(external_multi_sources[0].json_pattern).parent if external_multi_sources else external_parquet_multi_sources[0].parquet_root
    elif raw_sources is not None:
        if not isinstance(raw_sources, list) or not raw_sources:
            raise ValueError('datasets must be a non-empty list')
        for (index, source) in enumerate(raw_sources):
            if not isinstance(source, Mapping):
                raise TypeError(f'datasets[{index}] must be a mapping')
            source_route = str(source.get('route', '')).upper()
            if source_route not in TRAINABLE_ROUTES:
                raise ValueError(f'datasets[{index}].route is not trainable: {source_route!r}')
            if ROUTE_INPUT_MODE[source_route] != input_mode:
                raise ValueError(f'datasets[{index}] input mode does not match {route}: {source_route}')
            source_dir_text = str(source.get('dataset_dir', '')).strip()
            if not source_dir_text:
                raise ValueError(f'datasets[{index}].dataset_dir is required')
            sources.append(DatasetSource(route=source_route, dataset_dir=Path(source_dir_text).expanduser()))
        identities = {(source.route, source.dataset_dir) for source in sources}
        if len(identities) != len(sources):
            raise ValueError('datasets contains duplicate route/directory entries')
        dataset_dir = sources[0].dataset_dir
    else:
        dataset_dir_text = str(raw.get('dataset_dir', '')).strip()
        if not dataset_dir_text:
            raise ValueError('dataset_dir is required')
        dataset_dir = Path(dataset_dir_text).expanduser()
        sources.append(DatasetSource(route=route, dataset_dir=dataset_dir))
    output_dir = Path(str(raw.get('output_dir', ''))).expanduser()
    if not str(output_dir):
        raise ValueError('output_dir is required')
    parent_checkpoint_text = str(raw.get('parent_checkpoint', '')).strip()
    parent_checkpoint = Path(parent_checkpoint_text).expanduser() if parent_checkpoint_text else None
    if route == 'GENERAL-I2I' and parent_checkpoint is not None and (not (external_sources or external_parquet_edit_sources)):
        raise ValueError('GENERAL-I2I must initialize directly from the public T2I base')
    if route == 'GENERAL-MI2I' and parent_checkpoint is None:
        raise ValueError('GENERAL-MI2I requires the matching GENERAL-I2I parent checkpoint')
    if route in TRAINABLE_ROUTES and raw_sources is not None and (release_contract == 'train100k_v1'):
        raise ValueError('Task-specialist configs must bind exactly one route release')
    max_steps = int(training.get('max_train_steps', 0))
    save_steps = int(training.get('save_steps', 0))
    raw_checkpoint_steps = training.get('checkpoint_steps', ())
    if not isinstance(raw_checkpoint_steps, (list, tuple)):
        raise TypeError('training.checkpoint_steps must be a list of optimizer steps')
    if any((isinstance(step, bool) or not isinstance(step, int) for step in raw_checkpoint_steps)):
        raise TypeError('training.checkpoint_steps must contain integers')
    checkpoint_steps = tuple(raw_checkpoint_steps)
    resolution = int(training.get('resolution', 512))
    train_rows = int(training.get('train_rows', 100000))
    num_train_epochs = int(training.get('num_train_epochs', 1))
    expected_world_size = int(training.get('expected_world_size', 8))
    micro_batch_size = int(training.get('micro_batch_size', 1))
    formal_epoch_contract = bool(training.get('formal_epoch_contract', True))
    if max_steps <= 0 or save_steps <= 0:
        raise ValueError('max_train_steps/save_steps must be positive')
    if checkpoint_steps != tuple(sorted(set(checkpoint_steps))):
        raise ValueError('training.checkpoint_steps must be unique and strictly increasing')
    if any((step <= 0 or step >= max_steps for step in checkpoint_steps)):
        raise ValueError('training.checkpoint_steps must fall strictly before max_train_steps')
    if resolution < 64 or resolution % 16:
        raise ValueError('training.resolution must be >=64 and divisible by 16')
    accumulation = int(training.get('gradient_accumulation_steps', 1))
    if accumulation <= 0:
        raise ValueError('gradient_accumulation_steps must be positive')
    if min(train_rows, num_train_epochs, expected_world_size, micro_batch_size) <= 0:
        raise ValueError('Train rows/epochs/world size/microbatch must be positive')
    if micro_batch_size != 1:
        raise ValueError('The current teacher trainer supports micro_batch_size=1 only')
    global_batch = expected_world_size * micro_batch_size * accumulation
    expected_records = train_rows * num_train_epochs
    if formal_epoch_contract:
        if num_train_epochs != 1:
            raise ValueError('Formal teacher training is fixed to one epoch')
        if release_contract == 'train100k_v1':
            if expected_world_size != 8:
                raise ValueError('train100k_v1 formal training is fixed to 8 GPUs')
            if route in TRAINABLE_ROUTES and train_rows != 100000:
                raise ValueError('train100k_v1 task specialists are fixed to train-100k')
            if route in PARENT_INPUT_MODES and train_rows != 100000 * len(sources):
                raise ValueError('General-parent train_rows must equal the sum of its frozen 100k releases')
        if expected_records % global_batch:
            raise ValueError('Formal epoch records must divide exactly by global batch size')
        expected_steps = expected_records // global_batch
        if max_steps != expected_steps:
            raise ValueError(f'Formal one-epoch max_train_steps must be {expected_steps}, got {max_steps}')
        if route in TRAINABLE_ROUTES:
            expected_checkpoints = specialist_checkpoint_steps(max_steps)
            if checkpoint_steps != expected_checkpoints:
                raise ValueError(f'Formal specialists must save exactly at the 25/50/75% milestones: {expected_checkpoints}')
    precision = str(training.get('mixed_precision', 'bf16')).lower()
    if precision not in {'no', 'fp16', 'bf16'}:
        raise ValueError('mixed_precision must be no, fp16, or bf16')
    lr_scheduler = str(training.get('lr_scheduler', 'constant_with_warmup')).lower()
    if lr_scheduler not in {'constant', 'constant_with_warmup', 'linear', 'cosine', 'cosine_with_restarts', 'polynomial'}:
        raise ValueError(f'Unsupported training.lr_scheduler: {lr_scheduler}')
    lr_warmup_steps = int(training.get('lr_warmup_steps', 100))
    if lr_warmup_steps < 0 or lr_warmup_steps >= max_steps:
        raise ValueError('lr_warmup_steps must be >=0 and smaller than max_train_steps')
    rank = int(lora.get('rank', 32))
    alpha = int(lora.get('alpha', rank))
    if rank <= 0 or alpha <= 0:
        raise ValueError('LoRA rank and alpha must be positive')
    targets = tuple((str(value) for value in lora.get('target_modules') or ()))
    if not targets:
        targets = ('to_q', 'to_k', 'to_v', 'to_out.0', 'add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out') if backbone == 'sd35' else ('to_q', 'to_k', 'to_v', 'to_out.0')
    load_t5 = bool(training.get('load_t5', backbone == 'sd35'))
    if backbone == 'sd35' and (not load_t5):
        raise ValueError('SD3.5 teacher training requires the official third T5 text encoder')
    if backbone == 'zimage' and load_t5:
        raise ValueError('training.load_t5 only applies to SD3.5')
    max_sequence_length = int(training.get('max_sequence_length', 512 if backbone == 'zimage' else 256))
    expected_sequence_length = 512 if backbone == 'zimage' else 256
    if max_sequence_length != expected_sequence_length:
        raise ValueError(f'{backbone} formal teacher max_sequence_length must be {expected_sequence_length}')
    weighting_scheme = str(training.get('weighting_scheme', 'none' if backbone == 'zimage' else 'logit_normal')).lower()
    expected_weighting = 'none' if backbone == 'zimage' else 'logit_normal'
    if weighting_scheme != expected_weighting:
        raise ValueError(f'{backbone} formal teacher weighting_scheme must be {expected_weighting}')
    precondition_outputs = bool(training.get('precondition_outputs', backbone == 'sd35'))
    if precondition_outputs != (backbone == 'sd35'):
        raise ValueError('Only SD3.5 uses the official preconditioned-output training objective')
    strategy = str(conditioning.get('strategy', 'none')).lower()
    if input_mode == 't2i' and strategy != 'none':
        raise ValueError('T2I conditioning strategy must be none')
    if input_mode != 't2i' and strategy != 'native_edit_tokens':
        raise ValueError('I2I/MI2I teachers require conditioning.strategy=native_edit_tokens')
    inference_resolution = int(inference.get('resolution', 512))
    inference_steps = int(inference.get('num_inference_steps', 50 if backbone == 'zimage' else 40))
    inference_guidance_scale = float(inference.get('guidance_scale', 4.0 if backbone == 'zimage' else 4.5))
    inference_cfg_normalization = bool(inference.get('cfg_normalization', False))
    if inference_resolution != 512:
        raise ValueError('Formal teacher inference resolution must be 512')
    if inference_steps <= 0 or inference_guidance_scale <= 1.0:
        raise ValueError('Inference steps must be positive and CFG guidance must exceed 1')
    if backbone != 'zimage' and inference_cfg_normalization:
        raise ValueError('cfg_normalization is a Z-Image-only inference option')
    require_persistent = bool(raw.get('require_persistent_paths', False))
    if require_persistent:
        paths = {'output_dir': output_dir}
        paths.update({f'datasets[{index}].dataset_dir': source.dataset_dir for (index, source) in enumerate(sources)})
        if parent_checkpoint is not None:
            paths['parent_checkpoint'] = parent_checkpoint
        for (index, source) in enumerate(external_sources):
            paths[f'external_edit_datasets[{index}].json_pattern'] = Path(source.json_pattern)
            paths[f'external_edit_datasets[{index}].tar_index'] = source.tar_index
            if source.route_ledger is not None:
                paths[f'external_edit_datasets[{index}].route_ledger'] = source.route_ledger
        for (index, source) in enumerate(external_parquet_edit_sources):
            paths[f'external_edit_parquet_datasets[{index}].parquet_root'] = source.parquet_root
            paths[f'external_edit_parquet_datasets[{index}].audit_index'] = source.audit_index
            if source.route_ledger is not None:
                paths[f'external_edit_parquet_datasets[{index}].route_ledger'] = source.route_ledger
        for (index, source) in enumerate(external_multi_sources):
            paths[f'external_multi_datasets[{index}].json_pattern'] = Path(source.json_pattern)
            paths[f'external_multi_datasets[{index}].tar_index'] = source.tar_index
            if source.route_ledger is not None:
                paths[f'external_multi_datasets[{index}].route_ledger'] = source.route_ledger
        for (index, source) in enumerate(external_parquet_multi_sources):
            paths[f'external_multi_parquet_datasets[{index}].parquet_root'] = source.parquet_root
            paths[f'external_multi_parquet_datasets[{index}].audit_index'] = source.audit_index
            if source.route_ledger is not None:
                paths[f'external_multi_parquet_datasets[{index}].route_ledger'] = source.route_ledger
        for (label, value) in paths.items():
            if not _is_persistent(value):
                raise ValueError(f'{label} must be a valid storage path: {value}')
    normalized = json.loads(_canonical_json(raw))
    return TeacherConfig(path=path, raw=normalized, sha256=config_sha256(normalized), route=route, input_mode=input_mode, backbone=backbone, pretrained_model=pretrained_model, pretrained_revision=str(raw.get('pretrained_revision', '')).strip(), dataset_dir=dataset_dir, dataset_sources=tuple(sources), external_edit_sources=tuple(external_sources), external_parquet_edit_sources=tuple(external_parquet_edit_sources), external_multi_sources=tuple(external_multi_sources), external_parquet_multi_sources=tuple(external_parquet_multi_sources), parent_checkpoint=parent_checkpoint, output_dir=output_dir, seed=seed, resolution=resolution, train_rows=train_rows, num_train_epochs=num_train_epochs, expected_world_size=expected_world_size, micro_batch_size=micro_batch_size, formal_epoch_contract=formal_epoch_contract, max_train_steps=max_steps, save_steps=save_steps, checkpoint_steps=checkpoint_steps, learning_rate=float(training.get('learning_rate', 0.0001)), weight_decay=float(training.get('weight_decay', 0.0001)), lr_scheduler=lr_scheduler, lr_warmup_steps=lr_warmup_steps, gradient_accumulation_steps=accumulation, gradient_clip=float(training.get('gradient_clip', 1.0)), mixed_precision=precision, lora_rank=rank, lora_alpha=alpha, lora_dropout=float(lora.get('dropout', 0.0)), lora_target_modules=targets, gradient_checkpointing=bool(training.get('gradient_checkpointing', True)), load_t5=load_t5, max_sequence_length=max_sequence_length, weighting_scheme=weighting_scheme, precondition_outputs=precondition_outputs, logit_mean=float(training.get('logit_mean', 0.0)), logit_std=float(training.get('logit_std', 1.0)), mode_scale=float(training.get('mode_scale', 1.29)), condition_strategy=strategy, max_references=int(conditioning.get('max_references', 10)), inference_resolution=inference_resolution, inference_steps=inference_steps, inference_guidance_scale=inference_guidance_scale, inference_cfg_normalization=inference_cfg_normalization, require_persistent_paths=require_persistent, release_contract=release_contract)

def _is_persistent(path: Path) -> bool:
    return bool(str(path))
