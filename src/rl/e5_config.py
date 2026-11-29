"""Strict configuration and archive resolution for E5 reward RL."""
from __future__ import annotations
from src.public_paths import expand_environment
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
import yaml
from src.data.manifest import file_sha256
from src.rewards.normalization import RewardNormalization
from src.teacher.config import load_teacher_config

def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for (key, value) in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged

def _load_yaml_stack(path: Path, seen: tuple[Path, ...]=()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError('cyclic E5 config extends chain')
    raw = expand_environment(yaml.safe_load(path.read_text(encoding='utf-8')) or {})
    if not isinstance(raw, Mapping):
        raise TypeError('E5 RL config must be a mapping')
    parent = raw.get('extends')
    current = {key: value for (key, value) in raw.items() if key != 'extends'}
    if not parent:
        return current
    parent_path = (path.parent / str(parent)).resolve()
    return _deep_merge(_load_yaml_stack(parent_path, (*seen, path)), current)

def _persistent(path: Path, label: str) -> None:
    if not str(path):
        raise ValueError(f'{label} path is required')

def resolve_archived_checkpoint(archive: str | Path, *, expected_backbone: str, expected_route: str, require_files: bool) -> Path:
    """Resolve a bundle from card/lifecycle evidence, never an internal step label."""
    root = Path(archive)
    _persistent(root, 'initialization archive')
    if not require_files:
        return root
    candidates = [root] if (root / 'TEACHER_CARD.json').is_file() else [card.parent for card in root.rglob('TEACHER_CARD.json')]
    valid = []
    for candidate in candidates:
        card = json.loads((candidate / 'TEACHER_CARD.json').read_text(encoding='utf-8'))
        lora = candidate / 'pytorch_lora_weights.safetensors'
        artifacts = card.get('artifacts') or {}
        lifecycle_files = [parent / name for parent in (candidate, candidate.parent, candidate.parent.parent) for name in ('RUN_COMPLETE.json', 'TRAINING_ATTESTED.json', 'RUN_REPORT.json') if (parent / name).is_file()]
        if str(card.get('backbone', '')).lower() == expected_backbone.lower() and str(card.get('route', '')).upper() == expected_route.upper() and isinstance(card.get('judge_rl'), Mapping) and lora.is_file() and (artifacts.get('lora_sha256') == file_sha256(lora)) and lifecycle_files:
            valid.append(candidate)
    if len(valid) != 1:
        raise ValueError(f'archive must resolve exactly one matching checkpoint, found {valid}')
    return valid[0]

@dataclass(frozen=True)
class E5Route:
    logical_route: str
    rows: int
    components: tuple[str, ...]
    normalization_paths: tuple[Path, ...]

@dataclass(frozen=True)
class E5RLConfig:
    path: Path
    raw: Mapping[str, Any]
    sha256: str
    experiment: str
    run_id: str
    stage: str
    suite: str
    routes: tuple[E5Route, ...]
    data_package: Path
    initialization_archive: Path
    initialization_role: str
    teacher_config: Path
    output_dir: Path
    reward_endpoint: str
    route: str
    backbone: str = 'sd35'
    world_size: int = 6
    candidates_per_condition: int = 6
    conditions_per_update: int = 100
    seed: int = 2026
    resolution: int = 512
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    beta: float = 0.1
    kl_weight: float = 0.0001
    train_timesteps_per_sample: int = 9
    old_policy_decay_schedule: str = 'type1'
    current_policy_ema_schedule: str = 'official_warmup_0p9'
    timestep_min: float = 0.02
    timestep_max: float = 0.98
    sampler_steps: int = 10
    sampler_solver: str = 'flow'
    guidance_scale: float = 1.0
    save_every_updates: int = 10
    algorithm: str = 'nft'
    policy_lora_rank: int | None = 32
    policy_lora_alpha: int | None = 32
    policy_lora_init: str = 'default'
    policy_precision: str = 'bf16_native'
    condition_pool_adapter: str = 'e5-frozen-json-package-v1'
    reward_prompt_sha256: str = ''
    dataset_manifest_sha256: str = ''
    normalization_sha256: Mapping[str, str] | None = None
    reward_processing: str = 'standardized'
    reward_service_config: Path | None = None
    reward_service_config_sha256: str = ''
    reward_service_bindings: Mapping[str, Mapping[str, str]] | None = None
    unseen_probe_count: int = 0

    @property
    def reference_checkpoint(self) -> Path:
        return self.initialization_archive

    @property
    def condition_pool_size(self) -> int:
        return sum((route.rows for route in self.routes))

    @property
    def max_updates(self) -> int:
        return int(self.raw.get('max_optimizer_updates', self.condition_pool_size // self.conditions_per_update))

    def normalizations_for(self, logical_route: str) -> dict[str, RewardNormalization]:
        route = next((item for item in self.routes if item.logical_route == logical_route))
        return {component: RewardNormalization.from_file(path) for (component, path) in zip(route.components, route.normalization_paths)}

def load_e5_rl_config(path: str | Path, *, require_files: bool=False) -> E5RLConfig:
    config_path = Path(path).resolve()
    raw = _load_yaml_stack(config_path)
    experiment = str(raw.get('experiment', '')).upper()
    stage = str(raw.get('stage', ''))
    reward_processing = str(raw.get('reward_processing', 'standardized'))
    if reward_processing not in {'standardized', 'raw'}:
        raise ValueError('E5 reward_processing must be standardized or raw')
    suite = str(raw.get('suite', ''))
    run_id = str(raw.get('run_id', ''))
    if experiment not in {'E5-A', 'E5-B'}:
        raise ValueError('E5 experiment must be E5-A or E5-B')
    if stage not in {'reward_teacher', 'direct_rl'}:
        raise ValueError('E5 RL stage must be reward_teacher or direct_rl')
    if not run_id or not suite or suite == 'None':
        raise ValueError('E5 RL config requires run_id and reward suite')
    if int(raw.get('seed', 0)) != 2026:
        raise ValueError('E5 seed must be 2026')
    if str(raw.get('backbone', '')).lower() != 'sd35':
        raise ValueError('E5 is fixed to SD3.5-M')
    route_values = raw.get('routes')
    if not isinstance(route_values, list) or not route_values:
        raise ValueError('E5 RL config requires routes')
    routes = []
    for value in route_values:
        logical = str(value.get('logical_route', '')).upper()
        rows = int(value.get('rows', 0))
        components = tuple((str(item) for item in value.get('components', ())))
        normalization_paths = tuple((Path(str(item)) for item in value.get('normalizations', ())))
        if logical not in {'T2I-GENERAL', 'I2I-GENERAL'} or rows != 10000:
            raise ValueError('E5 RL routes require exactly 10k T2I-GENERAL/I2I-GENERAL rows')
        if not components:
            raise ValueError('E5 reward route requires at least one component')
        if reward_processing == 'standardized' and len(components) != len(normalization_paths):
            raise ValueError('standardized E5 reward requires one normalization per component')
        if reward_processing == 'raw' and (len(components) != 1 or normalization_paths):
            raise ValueError('raw E5 reward requires one unnormalized component per route')
        for normalization in normalization_paths:
            _persistent(normalization, 'reward normalization')
        if any(('qjudger' in item.lower() or 'internvl' in item.lower() for item in components)):
            raise ValueError('E1 Q-Judger teachers cannot be used as E5 rewards')
        routes.append(E5Route(logical, rows, components, normalization_paths))
    if len({route.logical_route for route in routes}) != len(routes):
        raise ValueError('E5 logical routes must be unique')
    if experiment == 'E5-A':
        if stage == 'direct_rl' and reward_processing != 'standardized':
            raise ValueError('E5-A three-reward direct RL requires component normalization')
        if tuple((route.logical_route for route in routes)) != ('T2I-GENERAL',):
            raise ValueError('E5-A RL consumes only General-T2I 10k')
        expected_components = 3 if stage == 'direct_rl' else 1
        if len(routes[0].components) != expected_components:
            raise ValueError('E5-A direct uses 3 rewards; each reward teacher uses 1')
        expected_a = {'pickscore', 'clipscore', 'hpsv2.1'} if stage == 'direct_rl' else {'PICKSCORE': {'pickscore'}, 'CLIPSCORE': {'clipscore'}, 'HPSV2.1': {'hpsv2.1'}}.get(suite.upper())
        if expected_a is None or set(routes[0].components) != expected_a:
            raise ValueError('E5-A suite/reward components differ from the preregistration')
    if experiment == 'E5-B' and stage == 'direct_rl' and ({route.logical_route for route in routes} != {'T2I-GENERAL', 'I2I-GENERAL'}):
        raise ValueError('E5-B direct joint RL requires T2I 10k and I2I 10k')
    if experiment == 'E5-B' and stage == 'reward_teacher' and (len(routes) != 1 or len(routes[0].components) != 1):
        raise ValueError('each E5-B reward teacher is an independent one-route policy')
    if experiment == 'E5-B':
        expected_b = {'RR': {'T2I-GENERAL': ('rational_t2i',), 'I2I-GENERAL': ('rational_edit',)}, 'EC': {'T2I-GENERAL': ('clipscore',), 'I2I-GENERAL': ('editscore',)}, 'UR2B': {'T2I-GENERAL': ('unifiedreward_t2i_2b',), 'I2I-GENERAL': ('unifiedreward_edit_2b',)}}.get(suite.upper())
        if expected_b is None or any((route.logical_route not in expected_b or route.components != expected_b[route.logical_route] for route in routes)):
            raise ValueError('E5-B suite/reward components differ from the preregistration')
        if suite.upper() == 'UR2B' and reward_processing != 'raw':
            raise ValueError('UR2B requires raw route-local rewards')
    if 'max_optimizer_updates' in raw:
        budget = int(raw['max_optimizer_updates'])
        if experiment != 'E5-B' or stage != 'direct_rl' or reward_processing != 'raw' or (len(routes) != 2) or (budget != 100):
            raise ValueError('E5-B alternating direct RL requires exactly 100 total optimizer updates')
    reward_service_config: Path | None = None
    reward_service_config_sha256 = ''
    reward_service_bindings: dict[str, dict[str, str]] = {}
    if reward_processing == 'raw':
        service_value = raw.get('reward_service_config')
        if not isinstance(service_value, str) or not service_value:
            raise ValueError('raw E5 reward requires a pinned reward_service_config')
        reward_service_config = Path(service_value)
        if not reward_service_config.is_absolute():
            reward_service_config = Path(__file__).resolve().parents[2] / reward_service_config
        reward_service_config = reward_service_config.resolve()
        service_raw = expand_environment(yaml.safe_load(reward_service_config.read_text(encoding='utf-8')))
        service_components = service_raw.get('components') if isinstance(service_raw, Mapping) else None
        expected_components = {name for route in routes for name in route.components}
        if not isinstance(service_components, Mapping) or set(service_components) != expected_components:
            raise ValueError('raw E5 service components differ from RL route components')
        for (name, binding) in service_components.items():
            if not isinstance(binding, Mapping):
                raise TypeError(f'raw E5 service binding is invalid: {name}')
            (kind, model, revision) = (str(binding.get(field, '')) for field in ('kind', 'model', 'revision'))
            if not kind or not model or len(revision) != 40 or any((character not in '0123456789abcdef' for character in revision.lower())):
                raise ValueError(f'raw E5 service model/revision is not pinned: {name}')
            reward_service_bindings[str(name)] = {'kind': kind, 'model': model, 'revision': revision}
        reward_service_config_sha256 = file_sha256(reward_service_config)
    if int(raw.get('world_size', 6)) != 6 or int(raw.get('candidates_per_condition', 6)) != 6:
        raise ValueError('E5 reward RL requires six policy ranks and K=6')
    if int(raw.get('conditions_per_update', 100)) != 100:
        raise ValueError('E5 reward RL requires 100 conditions per update')
    fixed_runtime = {'resolution': 512, 'learning_rate': 0.0003, 'weight_decay': 0.0001, 'gradient_clip': 1.0, 'algorithm': 'nft', 'beta': 0.1, 'kl_weight': 0.0001, 'train_timesteps_per_sample': 9, 'old_policy_decay_schedule': 'type1', 'current_policy_ema_schedule': 'official_warmup_0p9', 'timestep_min': 0.02, 'timestep_max': 0.98, 'sampler_steps': 10, 'sampler_solver': 'flow', 'guidance_scale': 1.0, 'policy_lora_rank': 32, 'policy_lora_alpha': 32, 'policy_lora_init': 'default', 'policy_precision': 'bf16_native', 'condition_pool_adapter': 'e5-frozen-json-package-v1', 'unseen_probe_count': 0}
    for (key, expected) in fixed_runtime.items():
        if raw.get(key) != expected:
            raise ValueError(f'E5 fixed runtime field changed: {key}={raw.get(key)!r}')
    if int(raw.get('save_every_updates', 0)) <= 0:
        raise ValueError('E5 save_every_updates must be positive')
    data_package = Path(str(raw.get('data_package', '')))
    output = Path(str(raw.get('output_dir', '')))
    archive = Path(str(raw.get('initialization_archive', '')))
    for (value, label) in ((data_package, 'data package'), (output, 'output'), (archive, 'archive')):
        _persistent(value, label)
    resolved = resolve_archived_checkpoint(archive, expected_backbone='sd35', expected_route='T2I-GENERAL' if experiment == 'E5-A' else 'I2I-GLOBAL', require_files=require_files)
    data_package_actual_sha256 = ''
    if require_files:
        if not data_package.is_file():
            raise FileNotFoundError(data_package)
        data_package_actual_sha256 = file_sha256(data_package)
        for route in routes:
            for normalization in route.normalization_paths:
                loaded = RewardNormalization.from_file(normalization)
                if loaded.route != route.logical_route or loaded.component not in route.components:
                    raise ValueError('reward normalization differs from its route/component binding')
    adapter_route = str(raw.get('adapter_route', '')).upper()
    if adapter_route not in {'T2I-GENERAL', 'I2I-GLOBAL'}:
        raise ValueError('adapter_route must be T2I-GENERAL or I2I-GLOBAL')
    total_rows = sum((route.rows for route in routes))
    if total_rows % 100:
        raise ValueError('E5 route rows must divide 100 conditions per update')
    reward_endpoint = str(raw.get('reward_endpoint', ''))
    parsed_endpoint = urlsplit(reward_endpoint)
    if parsed_endpoint.scheme not in {'http', 'https'} or not parsed_endpoint.netloc:
        raise ValueError('E5 reward_endpoint must be an HTTP(S) service')
    digest = _canonical_sha256(raw)
    teacher_config = Path(str(raw.get('teacher_config', '')))
    if not teacher_config.is_absolute():
        teacher_config = Path(__file__).resolve().parents[2] / teacher_config
    teacher_config = teacher_config.resolve()
    if not teacher_config.is_file():
        raise FileNotFoundError(teacher_config)
    teacher = load_teacher_config(teacher_config)
    if (teacher.backbone, teacher.route) != ('sd35', adapter_route):
        raise ValueError('E5 teacher config does not match its backbone/adapter route')
    cross_route = bool(raw.get('allow_cross_route_checkpoint', False))
    expected_checkpoint_route = str(raw.get('expected_checkpoint_route', '')).upper()
    needs_cross_route = experiment == 'E5-B' and adapter_route == 'T2I-GENERAL'
    if needs_cross_route and (not (cross_route and expected_checkpoint_route == 'I2I-GLOBAL')):
        raise ValueError('E5-B T2I policy requires explicit I2I-GLOBAL cross-route initialization')
    if not needs_cross_route and (cross_route or expected_checkpoint_route):
        raise ValueError('same-route E5 initialization cannot enable cross-route loading')
    normalization_sha256 = {f'{route.logical_route}:{component}': file_sha256(path) if require_files else _canonical_sha256(str(path)) for route in routes for (component, path) in zip(route.components, route.normalization_paths)}
    return E5RLConfig(path=config_path, raw=raw, sha256=digest, experiment=experiment, run_id=run_id, stage=stage, suite=suite, routes=tuple(routes), data_package=data_package, initialization_archive=resolved, initialization_role='student_and_rl_policy_initialization', teacher_config=teacher_config, output_dir=output, reward_endpoint=reward_endpoint, route=adapter_route, backbone='sd35', world_size=int(raw.get('world_size', 6)), candidates_per_condition=int(raw.get('candidates_per_condition', 6)), conditions_per_update=int(raw.get('conditions_per_update', 100)), seed=2026, resolution=int(raw['resolution']), learning_rate=float(raw['learning_rate']), weight_decay=float(raw['weight_decay']), gradient_clip=float(raw['gradient_clip']), beta=float(raw['beta']), kl_weight=float(raw['kl_weight']), train_timesteps_per_sample=int(raw['train_timesteps_per_sample']), old_policy_decay_schedule=str(raw['old_policy_decay_schedule']), current_policy_ema_schedule=str(raw['current_policy_ema_schedule']), timestep_min=float(raw['timestep_min']), timestep_max=float(raw['timestep_max']), sampler_steps=int(raw['sampler_steps']), sampler_solver=str(raw['sampler_solver']), guidance_scale=float(raw['guidance_scale']), save_every_updates=int(raw.get('save_every_updates', 10)), algorithm=str(raw['algorithm']), policy_lora_rank=int(raw['policy_lora_rank']), policy_lora_alpha=int(raw['policy_lora_alpha']), policy_lora_init=str(raw['policy_lora_init']), policy_precision=str(raw['policy_precision']), condition_pool_adapter=str(raw['condition_pool_adapter']), reward_prompt_sha256=digest, dataset_manifest_sha256=data_package_actual_sha256 if require_files else digest, normalization_sha256=normalization_sha256, reward_processing=reward_processing, reward_service_config=reward_service_config, reward_service_config_sha256=reward_service_config_sha256, reward_service_bindings=reward_service_bindings, unseen_probe_count=int(raw['unseen_probe_count']))
