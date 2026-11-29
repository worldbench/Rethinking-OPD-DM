"""YAML configuration loading and boundary validation."""
from __future__ import annotations
from src.public_paths import expand_environment
import copy
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Any
import yaml
DEFAULT_CONFIG: dict[str, Any] = {'backend': {'name': 'toy', 'options': {}}, 'method': {'name': 'danceopd', 'options': {}}, 'losses': {'representation': {'enabled': False, 'weight': 0.0, 'layers': [], 'normalize': False, 'schedule': 'constant', 'warmup_fraction': 0.2}}, 'teachers': [{'name': 'base'}], 'routing': {'require_explicit_route': True, 'routes': [{'name': 'default', 'teacher': 'base', 'weight': 1.0}]}, 'data': {'records': []}, 'training': {'output_dir': None, 'max_train_steps': 1, 'save_steps': 1, 'learning_rate': 0.001, 'weight_decay': 0.0, 'gradient_clip': 1.0, 'gradient_accumulation_steps': 1, 'seed': 2026, 'log_every': 10}}

class ConfigNode(Mapping[str, Any]):
    """Read-only nested mapping with attribute access."""

    def __init__(self, values: Mapping[str, Any]):
        frozen = {str(key): _freeze(value) for (key, value) in values.items()}
        self._values = MappingProxyType(frozen)

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getattr__(self, key: str) -> Any:
        try:
            return self._values[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def get_dotted(self, key: str, default: Any=None) -> Any:
        current: Any = self
        for part in key.split('.'):
            if not isinstance(current, Mapping) or part not in current:
                return default
            current = current[part]
        return current

    def to_dict(self) -> dict[str, Any]:
        return {key: _thaw(value) for (key, value) in self._values.items()}

def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return ConfigNode(value)
    if isinstance(value, list):
        return tuple((_freeze(item) for item in value))
    return value

def _thaw(value: Any) -> Any:
    if isinstance(value, ConfigNode):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return copy.deepcopy(value)

def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for (key, value) in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged

def resume_compatible_config(saved: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Return whether a strict resume changes only the DDP wait timeout."""

    def without_timeout(config: Mapping[str, Any]) -> dict[str, Any]:
        normalized = dict(config)
        backend = dict(normalized.get('backend') or {})
        options = dict(backend.get('options') or {})
        options.pop('distributed_timeout_seconds', None)
        backend['options'] = options
        normalized['backend'] = backend
        return normalized
    return without_timeout(saved) == without_timeout(current)

def load_config(path: str | Path) -> ConfigNode:
    return load_config_stack((path,))

def load_config_stack(paths: Iterable[str | Path], *, overrides: Mapping[str, Any] | None=None) -> ConfigNode:
    """Compose YAML files left-to-right and validate the merged configuration."""
    config_paths = tuple((Path(path) for path in paths))
    if not config_paths:
        raise ValueError('Config stack requires at least one path')
    merged: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
    for config_path in config_paths:
        merged = _deep_merge(merged, _load_yaml_mapping(config_path))
    if overrides is not None:
        merged = _deep_merge(merged, overrides)
    _validate_config(merged)
    return ConfigNode(merged)

def _load_yaml_mapping(config_path: Path) -> Mapping[str, Any]:
    with config_path.open('r', encoding='utf-8') as handle:
        raw = expand_environment(yaml.safe_load(handle) or {})
    if not isinstance(raw, Mapping):
        raise TypeError(f'Config must be a mapping: {config_path}')
    return raw

def _validate_config(config: Mapping[str, Any]) -> None:
    method_name = str(config['method'].get('name', '')).strip()
    if method_name.lower().replace('-', '') not in {'prefixopd', 'capabilitylocalizedopd', 'danceopd', 'flowopd', 'diffusionopd'}:
        raise ValueError('Public methods: prefixopd, danceopd, flowopd, diffusionopd')
    backend_name = str(config['backend'].get('name', '')).strip()
    if not method_name:
        raise ValueError('method.name is required')
    if not backend_name:
        raise ValueError('backend.name is required')
    backend_options = config['backend'].get('options', {})
    student_sources = backend_options.get('student_lora_sources')
    if student_sources not in (None, ''):
        if isinstance(student_sources, str):
            source_count = 1
        elif isinstance(student_sources, Sequence) and (not isinstance(student_sources, (bytes, bytearray))):
            source_count = len(student_sources)
        else:
            raise ValueError('backend.options.student_lora_sources must be a path sequence')
        if source_count <= 0:
            raise ValueError('backend.options.student_lora_sources must not be empty')
        merge = str(backend_options.get('student_lora_merge', 'mean' if source_count > 1 else 'fused_dual')).lower()
        if merge not in {'fused_dual', 'single', 'mean'}:
            raise ValueError('backend.options.student_lora_merge must be fused_dual, single, or mean')
        if merge in {'fused_dual', 'single'} and source_count != 1:
            raise ValueError(f'backend.options.student_lora_merge={merge} requires one source')
        if merge == 'mean' and source_count < 2:
            raise ValueError('backend.options.student_lora_merge=mean requires two sources')
    method_options = config['method'].get('options', {})
    method_key = method_name.lower().replace('-', '')
    if method_key == 'teacheradvantagediffusionopd':
        alpha = float(method_options.get('teacher_advantage_alpha', 0.01))
        routes = config['routing'].get('routes', ())
        route_names = {str(route.get('name')) for route in routes}
        query_mode = str(method_options.get('query_mode', 'dense_prefix')).lower()
        progresses = tuple((float(value) for value in method_options.get('query_progresses', ())))
        if backend_name != 'sd35' or route_names != {'T2I-GENERAL'} or any((not route.get('anchor_teacher') for route in routes)) or (not math.isfinite(alpha)) or (not 0.0 < alpha <= 0.2) or (query_mode != 'fixed_progress') or (int(method_options.get('k', 0)) != 3) or (progresses != (0.2, 0.3, 0.4)) or (str(backend_options.get('dynamics', 'ode')).lower() != 'ode') or (float(backend_options.get('noise_level', 0.0)) != 0.0) or (str(method_options.get('diffusion_weight_mode', 'transition')).lower() not in {'transition', 'paper', 'official_diffusion'}) or (str(method_options.get('teacher_distance_denominator', 'transition_variance')).lower() != 'transition_variance'):
            raise ValueError('TeacherAdvantageDiffusionOPD requires SD3.5 T2I, deterministic ODE, an anchor teacher, K3 at 20/30/40%, and a finite alpha in (0, 0.2]')
    if method_name.lower().replace('-', '') == 'flowopd':
        objective = method_options.get('objective')
        if objective is not None and str(objective).lower() not in {'ppo', 'gkd', 'direct'}:
            raise ValueError('FlowOPD objective must be ppo, gkd, or direct')
        reward_mode = method_options.get('reward_mode')
        if reward_mode is not None and str(reward_mode).lower() not in {'kl_only', 'gkd'}:
            raise ValueError('This backend supports FlowOPD reward_mode kl_only or gkd; task_only/mixed need an external reward pipeline')
        denominator = str(method_options.get('teacher_distance_denominator', 'noise_scale_squared')).lower()
        if denominator not in {'transition_variance', 'noise_scale_squared'}:
            raise ValueError('FlowOPD teacher_distance_denominator must be transition_variance or noise_scale_squared')
        mar_weight = float(method_options.get('mar_weight', method_options.get('beta', 0.0)))
        if mar_weight < 0:
            raise ValueError('FlowOPD mar_weight/beta must be non-negative')
    if method_name.lower().replace('-', '') in {'danceopd'}:
        if int(method_options.get('k', 1)) <= 0:
            raise ValueError('DanceOPD k must be positive')
    if method_name.lower().replace('-', '') in {'diffusionopd'}:
        if str(method_options.get('query_mode', 'dense_prefix')) != 'dense_prefix':
            raise ValueError('Public DiffusionOPD uses dense-prefix supervision')
    teacher_names = [str(item.get('name', '')).strip() for item in config['teachers']]
    if any((not name for name in teacher_names)):
        raise ValueError('Every teacher requires a non-empty name')
    if len(set(teacher_names)) != len(teacher_names):
        raise ValueError('Teacher names must be unique')
    transform_names = set()
    routes = config['routing'].get('routes', [])
    if not routes:
        raise ValueError('routing.routes must contain at least one hard route')
    route_names: list[str] = []
    for route in routes:
        name = str(route.get('name', '')).strip()
        teacher = str(route.get('teacher', '')).strip()
        if not name or not teacher:
            raise ValueError('Every route requires name and teacher')
        if teacher not in teacher_names and teacher not in transform_names:
            raise ValueError(f'Route {name!r} references unknown teacher {teacher!r}')
        anchor = route.get('anchor_teacher')
        if anchor not in (None, '') and str(anchor) not in teacher_names:
            raise ValueError(f'Route {name!r} references unknown teacher {anchor!r}')
        hard_teachers = route.get('hard_teacher_routes')
        if hard_teachers is not None:
            if not isinstance(hard_teachers, Sequence) or isinstance(hard_teachers, (str, bytes, bytearray)):
                raise ValueError(f'Route {name!r} hard_teacher_routes must be a teacher sequence')
            hard_teachers = tuple((str(value).strip() for value in hard_teachers))
            if not hard_teachers or len(set(hard_teachers)) != len(hard_teachers):
                raise ValueError(f'Route {name!r} hard_teacher_routes must contain unique teachers')
            unknown_hard = [value for value in hard_teachers if value not in teacher_names]
            if unknown_hard:
                raise ValueError(f'Route {name!r} hard_teacher_routes references unknown teacher(s): ' + ', '.join(unknown_hard))
            if teacher not in hard_teachers:
                raise ValueError(f'Route {name!r} default teacher must be in hard_teacher_routes')
            dispatch = str(route.get('teacher_dispatch', 'round_robin')).lower()
            if dispatch != 'round_robin':
                raise ValueError(f'Route {name!r} only supports teacher_dispatch=round_robin')
        route_names.append(name)
    if len(set(route_names)) != len(route_names):
        raise ValueError('Route names must be unique')
    accumulation_groups = config['routing'].get('accumulation_groups')
    if accumulation_groups is not None:
        if method_name.lower().replace('-', '') not in {'flowopd', 'diffusionopd'}:
            raise ValueError('routing.accumulation_groups is only valid for FlowOPD/DiffusionOPD')
        if not accumulation_groups:
            raise ValueError('routing.accumulation_groups must contain at least one route')
        unknown = [str(name) for name in accumulation_groups if str(name) not in route_names]
        if unknown:
            raise ValueError('routing.accumulation_groups references unknown routes: ' + ', '.join(unknown))
    records = config['data'].get('records') or []
    if config['routing'].get('require_explicit_route', True):
        for record in records:
            route = record.get('route')
            if not route:
                raise ValueError('Hard-route mode requires a route on every inline record')
            if str(route) not in route_names:
                raise ValueError(f'Record references unknown route {route!r}')
    training = config['training']
    if int(training.get('max_train_steps', 0)) <= 0:
        raise ValueError('training.max_train_steps must be positive')
    if int(training.get('save_steps', 0)) <= 0:
        raise ValueError('training.save_steps must be positive')
    if int(training.get('gradient_accumulation_steps', 0)) <= 0:
        raise ValueError('training.gradient_accumulation_steps must be positive')
    if int(training.get('micro_batch_size', 1)) != 1:
        raise ValueError('The built-in OPD backends require training.micro_batch_size=1; use gradient_accumulation_steps for the effective batch')
    checkpoint_count = training.get('checkpoint_count')
    if checkpoint_count is not None:
        count = int(checkpoint_count)
        if count <= 0:
            raise ValueError('training.checkpoint_count must be positive')
        if count > int(training.get('max_train_steps', 0)):
            raise ValueError('training.checkpoint_count cannot exceed max_train_steps')
    representation = config.get('losses', {}).get('representation', {})
    enabled = bool(representation.get('enabled', False))
    weight = float(representation.get('weight', 0.0))
    layers = representation.get('layers', [])
    schedule = str(representation.get('schedule', 'constant')).lower()
    warmup_fraction = float(representation.get('warmup_fraction', 0.2))
    if weight < 0:
        raise ValueError('losses.representation.weight must be non-negative')
    if enabled and weight <= 0:
        raise ValueError('Enabled representation loss requires weight > 0')
    if enabled and (not layers):
        raise ValueError('Enabled representation loss requires at least one layer')
    if any((int(layer) < 0 for layer in layers)):
        raise ValueError('losses.representation.layers must be non-negative')
    if schedule not in {'constant', 'early_decay'}:
        raise ValueError('losses.representation.schedule must be constant or early_decay')
    if not 0 < warmup_fraction <= 1:
        raise ValueError('losses.representation.warmup_fraction must be in (0, 1]')
    for key in ('teacher_cfg_scale', 'student_cfg_scale'):
        if key in training and float(training[key]) < 0:
            raise ValueError(f'training.{key} must be non-negative')
