"""Method- and backend-agnostic training engine."""
from __future__ import annotations
import json
import math
import random
import shutil
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Any
import torch
import yaml
from src.backends.base import OPDBackend
from src.backends.toy import ToyBackend
from src.config import ConfigNode, resume_compatible_config
from src.data import records_from_config
from src.data.formal_prefix import build_formal_route_streams, validate_formal_prefix_config
from src.methods import build_method_registry
from src.methods.base import MethodContext
from src.registry import Registry
from src.routing import HardRouter

@dataclass(frozen=True)
class RunSummary:
    method: str
    backend: str
    steps: int
    final_metrics: Mapping[str, float]
_FORMAL_TIMING_CONTRACT = 'active-update-wall-clock-v1: includes data, encoding, rollout, teacher/anchor forward, backward, optimizer, DDP, and first compile; excludes model load, checkpoint I/O, evaluation, and pauses; CUDA-synchronized max across ranks'

def _method_rollout(method, backend: OPDBackend, sample, route, options: Mapping[str, Any]):
    """Roll out the student only as far as the method's planned queries need."""
    planner = getattr(method, 'plan_rollout', None)
    if planner is None:
        return backend.rollout(sample)
    horizon = planner(sample=sample, route=route, n_states=backend.rollout_steps, options=options)
    if horizon is None:
        return backend.rollout(sample)
    return backend.prefix_rollout(sample, int(horizon))

def _formal_resume_config_matches(saved: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Keep the historical E1 timeout exception out of newer formal runs."""
    experiment = str((current.get('training') or {}).get('experiment', 'E1')).upper()
    if experiment == 'E1':
        return resume_compatible_config(saved, current)
    return saved == current

def _role_contract(config: ConfigNode) -> dict[str, Any]:
    """Resolve student and frozen-teacher provenance for every formal artifact."""
    training = config.training
    raw_sources = config.backend.options.get('student_lora_sources', ())
    sources = [str(raw_sources)] if isinstance(raw_sources, str) else list(raw_sources)
    student: dict[str, Any] = {'role': 'trainable_student', 'initialization_sources': sources}
    for key in ('student_initialization', 'student_initialization_step'):
        value = training.get(key)
        if value not in (None, ''):
            student[key] = value
    teachers: list[dict[str, Any]] = []
    for teacher in config.teachers:
        item: dict[str, Any] = {'name': str(teacher.name), 'role': 'frozen_teacher', 'teacher_bundle': str(teacher.get('teacher_bundle', ''))}
        for key in ('route', 'endpoint_kind', 'endpoint_step'):
            value = teacher.get(key)
            if value not in (None, ''):
                item[key] = value
        teachers.append(item)
    routes: list[dict[str, Any]] = []
    for route in config.routing.routes:
        item = {'name': str(route.name), 'teacher': str(route.teacher)}
        query_weighting = route.get('query_weighting')
        if query_weighting is not None:
            item['query_weighting'] = str(query_weighting)
        hard_teachers = tuple(route.get('hard_teacher_routes', ()))
        if hard_teachers:
            item['hard_teacher_routes'] = [str(value) for value in hard_teachers]
            item['teacher_dispatch'] = str(route.get('teacher_dispatch', 'round_robin'))
        routes.append(item)
    contract: dict[str, Any] = {'student': student, 'teachers': teachers, 'routes': routes}
    transforms = _target_transforms(config)
    if transforms:
        contract['target_transforms'] = {name: transform.to_dict() for (name, transform) in sorted(transforms.items())}
    return contract

def _target_transforms(config: ConfigNode):
    return {}

def _run_input_mode(config: ConfigNode) -> str:
    routes = tuple((str(route.name).upper() for route in config.routing.routes))
    if any((route.startswith('MI2I-') for route in routes)):
        return 'mi2i'
    if any((route.startswith('I2I-') for route in routes)):
        return 'i2i'
    return 't2i'

def build_backend_registry() -> Registry[OPDBackend]:
    return Registry[OPDBackend]('backend').with_entry('toy', ToyBackend).with_entry('sd35', _build_sd35_backend).with_entry('zimage', _build_zimage_backend)

def _build_sd35_backend(options) -> OPDBackend:
    from src.backends.sd35_diffusers import SD35DiffusersBackend
    return SD35DiffusersBackend(options)

def _build_zimage_backend(options) -> OPDBackend:
    if str(options.get('implementation', 'diffusers')).lower() != 'diffusers':
        raise ValueError('This release uses the official Diffusers Z-Image backend')
    from src.backends.zimage_diffusers import ZImageDiffusersBackend
    return ZImageDiffusersBackend(options)

class RethinkOPDEngine:

    def __init__(self, config: ConfigNode, *, resume_from: str | None=None, stop_after_step: int | None=None, method_registry=None, backend_registry=None) -> None:
        self._config = config
        self._resume_from = resume_from
        self._stop_after_step = stop_after_step
        self._method_registry = method_registry or build_method_registry()
        self._backend_registry = backend_registry or build_backend_registry()
        self._method_backend = None

    def _transform_metrics(self) -> dict[str, float]:
        return {}

    def validate(self) -> None:
        self._method_registry.resolve(str(self._config.method.name))
        self._backend_registry.resolve(str(self._config.backend.name))
        router = HardRouter.from_config(self._config.routing)
        if self._config.data.get('formal_prefix') is not None:
            if self._resume_from and Path(self._resume_from).resolve().parent != Path(str(self._config.training.output_dir)).resolve():
                raise ValueError('Formal resume checkpoint must stay inside the original output directory')
            if self._stop_after_step is not None:
                stop = int(self._stop_after_step)
                max_steps = int(self._config.training.max_train_steps)
                if not 1 <= stop <= max_steps:
                    raise ValueError('--stop-after-step must be within the formal run')
            spec = validate_formal_prefix_config(self._config.data, routing_names=[route.name for route in router.routes])
            for route in router.routes:
                teacher_count = len(route.hard_teacher_routes)
                if teacher_count and spec.local_subset_size % teacher_count:
                    raise ValueError(f'Formal hard teacher route {route.name!r} cannot distribute {spec.local_subset_size} rank-local samples equally among {teacher_count} teachers')
            return
        records = records_from_config(self._config.data)
        if self._stop_after_step is not None:
            raise ValueError('--stop-after-step is supported only by formal prefix runs')
        for record in records:
            router.resolve(record)

    def run(self) -> RunSummary:
        self.validate()
        training = self._config.training
        seed = int(training.seed)
        random.seed(seed)
        torch.manual_seed(seed)
        router = HardRouter.from_config(ConfigNode({**self._config.routing.to_dict(), 'seed': seed}))
        method = self._method_registry.create(str(self._config.method.name))
        route_names = tuple((str(route.name) for route in self._config.routing.routes))
        experiment = str(training.get('experiment', 'E1'))
        backend_options = {**self._config.backend.options.to_dict(), 'teachers': [teacher.to_dict() for teacher in self._config.teachers], 'output_dir': training.output_dir, 'learning_rate': training.learning_rate, 'weight_decay': training.weight_decay, 'gradient_clip': training.gradient_clip, 'seed': seed, 'method_name': self._config.method.name, 'method_options': self._config.method.options.to_dict(), 'input_mode': _run_input_mode(self._config), 'checkpoint_route': route_names[0] if experiment.upper() == 'E6' and len(route_names) == 1 else None, 'role_contract': _role_contract(self._config), 'run_contract': {'experiment': experiment, 'run_id': str(training.get('run_id', '')), 'task_group': str(training.get('task_group', ''))}, 'data_contract': {'routes': [route.to_dict() for route in self._config.data.get('routes', ())], 'formal_prefix': self._config.data.formal_prefix.to_dict() if self._config.data.get('formal_prefix') is not None else None}, 'representation_layers': list(self._config.losses.representation.layers) if bool(self._config.losses.representation.enabled) else []}
        if training.get('student_cfg_scale') is not None:
            backend_options['student_guidance_scale'] = float(training.student_cfg_scale)
        else:
            backend_options.setdefault('student_guidance_scale', float(backend_options.get('guidance_scale', 1.0)))
        if training.get('teacher_cfg_scale') is not None:
            backend_options['teacher_guidance_scale'] = float(training.teacher_cfg_scale)
        backend = self._backend_registry.create(str(self._config.backend.name), backend_options)
        backend.prepare()
        transforms = _target_transforms(self._config)
        self._method_backend = backend if transforms else backend
        if self._config.data.get('formal_prefix') is not None:
            resume_state = backend.resume(self._resume_from) if self._resume_from else None
            return self._run_formal_prefix(backend, router, method, resume_state=resume_state)
        if self._resume_from:
            raise ValueError('--resume-from is currently supported only by formal prefix runs')
        records = records_from_config(self._config.data)
        max_steps = int(training.max_train_steps)
        save_steps = int(training.save_steps)
        log_every = max(1, int(training.log_every))
        accumulation = int(training.get('gradient_accumulation_steps', 1))
        micro_batch_size = int(training.get('micro_batch_size', 1))
        configured_group_size = int(self._config.method.options.get('group_size', self._config.method.options.get('num_image_per_prompt', 1)))
        if accumulation <= 0:
            raise ValueError('gradient_accumulation_steps must be positive')
        if micro_batch_size != 1:
            raise ValueError('The built-in single-sample backends require micro_batch_size=1; use gradient_accumulation_steps for the effective batch')
        if configured_group_size <= 0:
            raise ValueError('method.options.group_size must be positive')
        world_size = max(1, int(backend.num_processes))
        if configured_group_size % world_size:
            raise ValueError(f'method.options.group_size must be divisible by backend.num_processes for an exact global rollout group: {configured_group_size} % {world_size}')
        group_size = configured_group_size // world_size
        final_metrics: Mapping[str, float] = {}
        accumulation_groups = self._config.routing.get('accumulation_groups')
        grouped_routes = router.accumulation_routes(accumulation_groups)
        if accumulation_groups:
            records_by_route: dict[str, tuple] = defaultdict(tuple)
            grouped: dict[str, list] = defaultdict(list)
            for record in records:
                if not record.route:
                    raise ValueError('routing.accumulation_groups requires an explicit route on every record')
                grouped[record.route].append(record)
            records_by_route = {key: tuple(value) for (key, value) in grouped.items()}
            route_iterators = {}
            for route in grouped_routes:
                if route.name not in records_by_route:
                    raise ValueError(f'No records are available for accumulation route {route.name!r}')
                route_iterators[route.name] = cycle(records_by_route[route.name])
            record_iterator = None
        else:
            record_iterator = cycle(records)
            route_iterators = {}
        try:
            for step in range(1, max_steps + 1):
                if accumulation_groups:
                    batch = []
                    for scheduled_route in grouped_routes:
                        for _ in range(accumulation):
                            sample = next(route_iterators[scheduled_route.name])
                            batch.append((sample, router.resolve(sample)))
                else:
                    batch = [((sample := next(record_iterator)), router.resolve(sample)) for _ in range(accumulation)]
                work: list[tuple[MethodContext, int, str, object]] = []
                for (sample, route) in batch:
                    for _ in range(group_size):
                        trajectory = _method_rollout(method, backend, sample, route, self._config.method.options)
                        context = MethodContext(backend=self._method_backend, sample=sample, route=route, trajectory=trajectory, options=self._config.method.options, loss_options=self._config.losses, step=step, max_steps=max_steps)
                        term_count = method.term_count(context)
                        if term_count <= 0:
                            raise RuntimeError('Distillation method produced no loss terms')
                        reduction = method.loss_reduction(context)
                        if reduction not in {'mean', 'sum'}:
                            raise ValueError('Distillation method loss_reduction must be mean or sum')
                        work.append((context, term_count, reduction, iter(method.compute_terms(context))))
                metric_sums: dict[str, float] = defaultdict(float)
                metric_terms = 0
                for (work_index, (context, term_count, reduction, terms)) in enumerate(work):
                    denominator = len(work) * (term_count if reduction == 'mean' else 1)
                    for term_index in range(term_count):
                        sync = work_index == len(work) - 1 and term_index == term_count - 1
                        with backend.gradient_sync_context(sync=sync):
                            try:
                                result = next(terms)
                            except StopIteration as error:
                                raise RuntimeError('Method yielded fewer terms than term_count') from error
                            with backend.gradient_target_context(result.gradient_target):
                                backend.backward(result.loss / float(denominator))
                        for (key, value) in result.metrics.items():
                            metric_sums[key] += float(value)
                        metric_terms += 1
                    try:
                        next(terms)
                    except StopIteration:
                        pass
                    else:
                        raise RuntimeError('Method yielded more terms than term_count')
                backend.optimizer_step()
                final_metrics = {key: value / metric_terms for (key, value) in metric_sums.items()}
                final_metrics.update(self._transform_metrics())
                if backend.is_main_process and (step % log_every == 0 or step == max_steps):
                    metric_text = ' '.join((f'{key}={value:.6f}' for (key, value) in final_metrics.items()))
                    route_names = ','.join(sorted({context.route.name for (context, *_) in work}))
                    print(f'[RethinkOPD] step={step}/{max_steps} method={self._config.method.name} routes={route_names} batch={len(work)} {metric_text}', flush=True)
                if step % save_steps == 0 or step == max_steps:
                    backend.save(step)
        finally:
            backend.close()
        return RunSummary(method=str(self._config.method.name), backend=str(self._config.backend.name), steps=max_steps, final_metrics=final_metrics)

    def _run_formal_prefix(self, backend, router, method, *, resume_state: Mapping | None=None) -> RunSummary:
        training = self._config.training
        if str(training.output_dir) in {'', 'None'}:
            raise ValueError('Formal OPD requires training.output_dir')
        output_dir = Path(str(training.output_dir))
        method_key = str(self._config.method.name).lower().replace('-', '')
        is_dance = method_key == 'danceopd'
        task_group = str(training.get('task_group', '')).upper()
        budget_value = training.get('time_budget_path')
        if not task_group or budget_value in (None, ''):
            raise ValueError('Formal OPD requires training.task_group and training.time_budget_path')
        budget_path = Path(str(budget_value))
        if is_dance and budget_path != output_dir / 'TIME_BUDGET.json':
            raise ValueError('Dance time budget must be written inside its own run')
        routing_names = [route.name for route in router.routes]
        saved = dict(resume_state or {})
        exact_in_budget = bool(training.get('exact_in_budget_endpoint', False))
        method_state = saved.get('method_state')
        if method_state is not None:
            restore = getattr(method, 'load_state_dict', None)
            if not callable(restore):
                raise ValueError('Resume method cannot restore its recorded state')
            restore(method_state, backend=backend, options=self._config.method.options)
        if saved:
            saved_config = saved.get('resolved_config')
            if not isinstance(saved_config, Mapping) or not _formal_resume_config_matches(saved_config, self._config.to_dict()):
                raise ValueError('Resume checkpoint does not match the resolved config')
            local_consumed = {str(key).upper(): int(value) for (key, value) in (saved.get('local_consumed_per_route') or {}).items()}
            initial_step = int(saved.get('global_step', -1))
            next_route = str(saved.get('next_route') or '').upper()
            timing = dict(saved.get('timing') or {})
            cumulative_training_seconds = float(timing.get('cumulative_training_seconds', -1.0))
            if cumulative_training_seconds < 0:
                raise ValueError('Formal OPD resume checkpoint lacks cumulative timing')
            time_matched = dict(saved.get('time_matched') or {})
        else:
            local_consumed = {}
            initial_step = 0
            next_route = ''
            cumulative_training_seconds = 0.0
            time_matched = {}
        time_budget = None
        if not is_dance:
            time_budget = _read_time_budget(budget_path, task_group=task_group, expected_reference_run=str(training.get('dance_reference_run', f'B1-{task_group}-Dance')), current_hardware=backend.training_hardware())
            saved_budget = saved.get('time_budget')
            if saved and saved_budget != time_budget:
                raise ValueError("Resume checkpoint's frozen time budget changed")
        elif saved.get('time_budget') not in (None, {}):
            raise ValueError('Dance checkpoints must not contain an external time budget')
        (spec, streams) = build_formal_route_streams(self._config.data, routing_names=routing_names, process_index=backend.process_index, num_processes=backend.num_processes, local_offsets=local_consumed)
        accumulation = int(training.get('gradient_accumulation_steps', 0))
        micro_batch_size = int(training.get('micro_batch_size', 1))
        if accumulation <= 0:
            raise ValueError('gradient_accumulation_steps must be positive')
        if micro_batch_size != 1:
            raise ValueError('Formal zero-copy OPD currently requires micro_batch_size=1')
        updates_per_route = math.ceil(spec.local_subset_size / accumulation)
        expected_steps = updates_per_route * len(streams)
        max_steps = int(training.max_train_steps)
        if max_steps != expected_steps:
            raise ValueError(f'Formal prefix requires max_train_steps={expected_steps}, got {max_steps}')
        checkpoints = evenly_spaced_checkpoint_steps(max_steps, int(training.get('checkpoint_count', 0)))
        startup_checkpoint_step = None if is_dance else int(training.get('startup_checkpoint_step', 0)) or None
        if startup_checkpoint_step is not None and (not 1 <= startup_checkpoint_step < checkpoints[0]):
            raise ValueError('Flow/Diffusion startup_checkpoint_step must precede the first retained checkpoint')
        time_matched_step = int(time_matched.get('global_step', -1))
        valid_resume_steps = {0, *checkpoints}
        if startup_checkpoint_step is not None:
            valid_resume_steps.add(startup_checkpoint_step)
        if time_matched.get('endpoint') == 'time-matched' and time_matched_step > 0:
            valid_resume_steps.add(time_matched_step)
        if initial_step not in valid_resume_steps:
            raise ValueError('Formal OPD resume must start from a progress or time-matched checkpoint')
        stop_after_step = int(self._stop_after_step) if self._stop_after_step is not None else None
        if stop_after_step is not None:
            if not 1 <= stop_after_step <= max_steps:
                raise ValueError('--stop-after-step must be within the formal run')
            if stop_after_step <= initial_step:
                raise ValueError('--stop-after-step must be after the resume checkpoint')
        log_every = max(1, int(training.log_every))
        self._write_formal_contract(backend=backend, streams=streams, selection={'selection': str(self._config.data.formal_prefix.get('selection', 'formal-e1-json-stratified-v1')), 'experiment': str(training.get('experiment', 'E1')), 'run_id': str(training.get('run_id', output_dir.name)), 'population_size_per_route': spec.population_size_per_route, 'subset_start_per_route': spec.subset_start_per_route, 'subset_size_per_route': spec.subset_size_per_route, 'expected_world_size': spec.expected_world_size, 'checkpoint_count': len(checkpoints), 'checkpoint_steps': list(checkpoints), 'startup_checkpoint_step': startup_checkpoint_step, 'roles': _role_contract(self._config)}, resume=bool(saved))
        consumed = {stream.route: local_consumed.get(stream.route, 0) for stream in streams}
        remaining = {stream.route: stream.local_size - consumed[stream.route] for stream in streams}
        final_metrics: Mapping[str, float] = {}
        step = initial_step
        stopped_early = False
        training_completed = False
        last_in_budget = None
        last_update_seconds = float((saved.get('timing') or {}).get('last_update_seconds', 0.0))
        replaced_checkpoint_step = int(time_matched['replaced_checkpoint_step']) if time_matched.get('replaced_checkpoint_step') is not None else None
        ordered_streams = streams
        if next_route:
            try:
                start = next((index for (index, stream) in enumerate(streams) if stream.route == next_route))
            except StopIteration as error:
                raise ValueError(f'Resume next_route is unknown: {next_route}') from error
            ordered_streams = streams[start:] + streams[:start]
        try:
            while any(remaining.values()):
                for (stream_index, stream) in enumerate(ordered_streams):
                    route_remaining = remaining[stream.route]
                    if route_remaining <= 0:
                        continue
                    backend.synchronize_training()
                    update_started = time.perf_counter()
                    begin_update = getattr(method, 'begin_update', None)
                    if callable(begin_update):
                        begin_update(backend=backend, route_name=stream.route, step=step + 1, options=self._config.method.options)
                    local_batch = min(accumulation, route_remaining)
                    metric_sums: dict[str, float] = defaultdict(float)
                    metric_terms = 0
                    for sample_index in range(local_batch):
                        sample = next(stream.records)
                        route = router.resolve(sample)
                        trajectory = _method_rollout(method, backend, sample, route, self._config.method.options)
                        context = MethodContext(backend=self._method_backend, sample=sample, route=route, trajectory=trajectory, options=self._config.method.options, loss_options=self._config.losses, step=step + 1, max_steps=max_steps)
                        term_count = method.term_count(context)
                        if term_count <= 0:
                            raise RuntimeError('Distillation method produced no loss terms')
                        reduction = method.loss_reduction(context)
                        if reduction not in {'mean', 'sum'}:
                            raise ValueError('Distillation method loss_reduction must be mean or sum')
                        terms = iter(method.compute_terms(context))
                        denominator = local_batch * (term_count if reduction == 'mean' else 1)
                        for term_index in range(term_count):
                            sync = sample_index == local_batch - 1 and term_index == term_count - 1
                            with backend.gradient_sync_context(sync=sync):
                                try:
                                    result = next(terms)
                                except StopIteration as error:
                                    raise RuntimeError('Method yielded fewer terms than term_count') from error
                                with backend.gradient_target_context(result.gradient_target):
                                    backend.backward(result.loss / float(denominator))
                            for (key, value) in result.metrics.items():
                                metric_sums[key] += float(value)
                            metric_terms += 1
                        try:
                            next(terms)
                        except StopIteration:
                            pass
                        else:
                            raise RuntimeError('Method yielded more terms than term_count')
                    projection_metrics = {}
                    isolation_metrics = {}
                    isolation_after = self._config.method.options.get('anchor_lora_isolation_after_step')
                    if isolation_after is not None:
                        isolation_metrics = backend.isolate_edit_gradient(stream.route, step=step + 1, after_step=int(isolation_after))
                    ownership_metrics = {}
                    backend.optimizer_step()
                    optimizer_metrics = {}
                    backend.synchronize_training()
                    last_update_seconds = backend.max_training_seconds(time.perf_counter() - update_started)
                    if not math.isfinite(last_update_seconds) or last_update_seconds < 0:
                        raise RuntimeError('Formal OPD update timing is invalid')
                    cumulative_training_seconds += last_update_seconds
                    remaining[stream.route] -= local_batch
                    consumed[stream.route] += local_batch
                    step += 1
                    end_update = getattr(method, 'end_update', None)
                    if callable(end_update):
                        end_update(backend=backend, route_name=stream.route, step=step, seconds=last_update_seconds)
                    final_metrics = {key: value / metric_terms for (key, value) in metric_sums.items()}
                    final_metrics.update(projection_metrics)
                    final_metrics.update(isolation_metrics)
                    final_metrics.update(ownership_metrics)
                    final_metrics.update(optimizer_metrics)
                    final_metrics.update(self._transform_metrics())
                    if backend.is_main_process and (step % log_every == 0 or step == max_steps):
                        metric_text = ' '.join((f'{key}={value:.6f}' for (key, value) in final_metrics.items()))
                        message = f'[RethinkOPD] step={step}/{max_steps} method={self._config.method.name} route={stream.route} local_batch={local_batch} update_seconds={last_update_seconds:.3f} training_seconds={cumulative_training_seconds:.3f} {metric_text}'
                        print(message, flush=True)
                        with (output_dir / 'TRAINING.log').open('a', encoding='utf-8') as handle:
                            handle.write(message + '\n')
                    if backend.is_main_process:
                        _append_jsonl(output_dir / 'PROGRESS.jsonl', {'version': 1, 'event': 'update', 'global_step': step, 'max_train_steps': max_steps, 'route': stream.route, 'local_batch': local_batch, 'telemetry_scope': 'main-process-local-shard', 'local_consumed_per_route': dict(consumed), 'cumulative_training_seconds': cumulative_training_seconds, 'metrics': dict(final_metrics)})
                    next_route_name = ordered_streams[(stream_index + 1) % len(ordered_streams)].route
                    is_final = step == max_steps
                    current_engine_state = _formal_training_state(config=self._config, step=step, consumed=consumed, next_route=next_route_name, cumulative_training_seconds=cumulative_training_seconds, last_update_seconds=last_update_seconds, time_budget=time_budget, time_matched=time_matched, method_state=_method_training_state(method))
                    if exact_in_budget and (not is_dance) and (not time_matched) and (not is_final) and (cumulative_training_seconds <= float(time_budget['training_seconds'])):
                        last_in_budget = {'step': step, 'seconds': cumulative_training_seconds, 'engine': current_engine_state, 'snapshot': backend.capture_training_snapshot()}
                    if not is_dance and (not time_matched) and (cumulative_training_seconds >= float(time_budget['training_seconds']) or is_final):
                        reached_budget = cumulative_training_seconds >= float(time_budget['training_seconds'])
                        endpoint = 'final' if is_final else 'time-matched'
                        endpoint_step = step
                        endpoint_seconds = cumulative_training_seconds
                        captured_snapshot = None
                        endpoint_engine_state = current_engine_state
                        if exact_in_budget and cumulative_training_seconds > float(time_budget['training_seconds']):
                            if last_in_budget is None:
                                raise RuntimeError('No completed update exists inside the registered time budget')
                            endpoint = 'time-matched'
                            endpoint_step = int(last_in_budget['step'])
                            endpoint_seconds = float(last_in_budget['seconds'])
                            endpoint_engine_state = last_in_budget['engine']
                            captured_snapshot = last_in_budget['snapshot']
                        replaced_checkpoint_step = None if endpoint == 'final' else min(checkpoints[:-1], key=lambda candidate: (abs(candidate - endpoint_step), candidate))
                        time_matched = {'endpoint': endpoint, 'reached_budget': reached_budget, 'target_seconds': float(time_budget['training_seconds']), 'actual_seconds': endpoint_seconds, 'overshoot_seconds': max(0.0, endpoint_seconds - float(time_budget['training_seconds'])), 'global_step': endpoint_step, 'local_consumed_per_route': dict(endpoint_engine_state['local_consumed_per_route']), 'replaced_checkpoint_step': replaced_checkpoint_step}
                        if exact_in_budget:
                            time_matched.update({'endpoint_contract': 'last-completed-update-at-or-below-budget-v1', 'crossing_step': step if cumulative_training_seconds > float(time_budget['training_seconds']) else None, 'crossing_training_seconds': cumulative_training_seconds if cumulative_training_seconds > float(time_budget['training_seconds']) else None})
                        if endpoint != 'final':
                            save_options = {'captured_snapshot': captured_snapshot} if captured_snapshot is not None else {}
                            backend.save(endpoint_step, checkpoint_name='time-matched', training_state={**endpoint_engine_state, 'time_matched': dict(time_matched)}, **save_options)
                            backend.wait_for_everyone()
                            if backend.is_main_process:
                                _write_json(output_dir / 'TIME_MATCHED.json', time_matched)
                                replaced = output_dir / f'step-{replaced_checkpoint_step}'
                                if replaced.is_dir():
                                    shutil.rmtree(replaced)
                            backend.wait_for_everyone()
                        last_in_budget = None
                    is_startup_checkpoint = step == startup_checkpoint_step
                    should_save_progress = (step in checkpoints or step == stop_after_step or is_startup_checkpoint) and (not (time_matched.get('endpoint') == 'time-matched' and time_matched.get('global_step') == step)) and (step != replaced_checkpoint_step)
                    if should_save_progress:
                        backend.save(step, final=is_final, training_state={**current_engine_state, 'time_matched': dict(time_matched)})
                        backend.wait_for_everyone()
                        if backend.is_main_process and is_startup_checkpoint:
                            _write_json(output_dir / 'STARTUP_VALIDATION.json', {'version': 1, 'global_step': step, 'training_seconds': cumulative_training_seconds, 'checkpoint': f'step-{step}', 'temporary_checkpoint': True, 'continued_same_formal_run': True})
                    if startup_checkpoint_step is not None and step == checkpoints[0]:
                        backend.wait_for_everyone()
                        if backend.is_main_process:
                            startup = output_dir / f'step-{startup_checkpoint_step}'
                            if startup.is_dir():
                                shutil.rmtree(startup)
                        backend.wait_for_everyone()
                    if stop_after_step == step:
                        stopped_early = True
                        break
                if stopped_early:
                    break
            backend.wait_for_everyone()
            if not stopped_early and step == max_steps:
                if is_dance:
                    budget = {'version': 1, 'task_group': task_group, 'reference_run': output_dir.name, 'reference_checkpoint': 'final', 'global_step': step, 'training_seconds': cumulative_training_seconds, 'timing_contract': _FORMAL_TIMING_CONTRACT, 'hardware': dict(backend.training_hardware())}
                    dance_endpoint = {'endpoint': 'final', 'reached_budget': True, 'target_seconds': cumulative_training_seconds, 'actual_seconds': cumulative_training_seconds, 'overshoot_seconds': 0.0, 'global_step': step, 'local_consumed_per_route': dict(consumed), 'replaced_checkpoint_step': None}
                    if backend.is_main_process:
                        _write_json(budget_path, budget)
                        _write_json(output_dir / 'TIME_MATCHED.json', dance_endpoint)
                        _write_checkpoint_retention(output_dir, checkpoints=checkpoints, time_matched=dance_endpoint)
                elif backend.is_main_process:
                    _write_json(output_dir / 'TIME_MATCHED.json', time_matched)
                    _write_checkpoint_retention(output_dir, checkpoints=checkpoints, time_matched=time_matched)
                backend.wait_for_everyone()
                if backend.is_main_process:
                    completion = {'version': 1, 'status': 'complete', 'experiment': str(training.get('experiment', 'E1')), 'run_id': str(training.get('run_id', output_dir.name)), 'method': str(self._config.method.name), 'global_step': step, 'max_train_steps': max_steps, 'seed': int(training.seed), 'local_consumed_per_route': dict(consumed), 'final_checkpoint': 'final', 'roles': _role_contract(self._config)}
                    _write_json(output_dir / 'RUN_COMPLETE.json', completion)
                    _append_jsonl(output_dir / 'LIFECYCLE.jsonl', {**completion, 'event': 'complete'})
            training_completed = not stopped_early and step == max_steps
        finally:
            try:
                close_method = getattr(method, 'close', None)
                if callable(close_method):
                    close_method(completed=training_completed)
            finally:
                backend.close()
        if not stopped_early and step != max_steps:
            raise RuntimeError(f'Formal run completed {step} updates, expected {max_steps}')
        return RunSummary(method=str(self._config.method.name), backend=str(self._config.backend.name), steps=step, final_metrics=final_metrics)

    def _write_formal_contract(self, *, backend, streams, selection, resume: bool) -> None:
        if not backend.is_main_process:
            return
        output_dir = Path(str(self._config.training.output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        resolved = output_dir / 'resolved_config.yaml'
        contract = output_dir / 'SELECTION_CONTRACT.json'
        resolved_text = yaml.safe_dump(self._config.to_dict(), sort_keys=True)
        contract_text = json.dumps({**selection, 'routes': [stream.contract() for stream in streams]}, indent=2, sort_keys=True) + '\n'
        if resume:
            if not resolved.is_file() or not contract.is_file():
                raise FileNotFoundError('Resume output lacks its frozen run contracts')
            prior_config = yaml.safe_load(resolved.read_text(encoding='utf-8'))
            if not isinstance(prior_config, Mapping) or not _formal_resume_config_matches(prior_config, self._config.to_dict()):
                raise ValueError('Resume resolved_config.yaml changed')
            if contract.read_text(encoding='utf-8') != contract_text:
                raise ValueError('Resume SELECTION_CONTRACT.json changed')
            _append_jsonl(output_dir / 'LIFECYCLE.jsonl', {'version': 1, 'event': 'resume', 'experiment': str(self._config.training.get('experiment', 'E1')), 'run_id': str(self._config.training.get('run_id', output_dir.name)), 'seed': int(self._config.training.seed), 'resume_from': str(Path(self._resume_from).resolve())})
            return
        if resolved.exists() or contract.exists():
            raise FileExistsError(f'Formal output directory is already bound: {output_dir}')
        resolved.write_text(resolved_text, encoding='utf-8')
        contract.write_text(contract_text, encoding='utf-8')
        _append_jsonl(output_dir / 'LIFECYCLE.jsonl', {'version': 1, 'event': 'start', 'experiment': str(self._config.training.get('experiment', 'E1')), 'run_id': str(self._config.training.get('run_id', output_dir.name)), 'seed': int(self._config.training.seed)})

def _method_training_state(method):
    state = getattr(method, 'state_dict', None)
    return state() if callable(state) else None

def _formal_training_state(*, config: ConfigNode, step: int, consumed: Mapping[str, int], next_route: str, cumulative_training_seconds: float, last_update_seconds: float, time_budget: Mapping[str, Any] | None, time_matched: Mapping[str, Any], method_state=None) -> dict[str, Any]:
    return {'global_step': int(step), 'local_consumed_per_route': dict(consumed), 'next_route': str(next_route), 'resolved_config': config.to_dict(), 'timing': {'contract': _FORMAL_TIMING_CONTRACT, 'cumulative_training_seconds': float(cumulative_training_seconds), 'last_update_seconds': float(last_update_seconds)}, 'time_budget': dict(time_budget) if time_budget is not None else None, 'time_matched': dict(time_matched), 'method_state': method_state}

def _read_time_budget(path: Path, *, task_group: str, expected_reference_run: str, current_hardware: Mapping[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f'The corresponding DanceOPD time budget is not ready: {path}')
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or raw.get('version') != 1:
        raise ValueError(f'Invalid DanceOPD time budget: {path}')
    if str(raw.get('task_group', '')).upper() != task_group:
        raise ValueError(f'DanceOPD time budget task group mismatch: {path}')
    if raw.get('reference_run') != expected_reference_run:
        raise ValueError(f'DanceOPD time budget reference run mismatch: {path}')
    if raw.get('reference_checkpoint') != 'final':
        raise ValueError(f'DanceOPD time budget must reference final: {path}')
    seconds = float(raw.get('training_seconds', 0.0))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f'DanceOPD time budget has invalid training seconds: {path}')
    if raw.get('timing_contract') != _FORMAL_TIMING_CONTRACT:
        raise ValueError(f'DanceOPD time budget timing contract mismatch: {path}')
    hardware = raw.get('hardware') or {}
    if int(hardware.get('gpu_count', -1)) != int(current_hardware.get('gpu_count', -2)):
        raise ValueError(f'DanceOPD time budget GPU count mismatch: {path}')
    reference_model = hardware.get('gpu_model')
    current_model = current_hardware.get('gpu_model')
    if reference_model and current_model and (reference_model != current_model):
        raise ValueError(f'DanceOPD time budget GPU model mismatch: {path}')
    return raw

def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f'{path.name}.pending')
    pending.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + '\n', encoding='utf-8')
    pending.replace(path)

def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(dict(payload), sort_keys=True) + '\n')

def _write_checkpoint_retention(output_dir: Path, *, checkpoints: tuple[int, ...], time_matched: Mapping[str, Any]) -> None:
    retained = sorted((child.name for child in output_dir.iterdir() if child.is_dir() and (child.name == 'final' or child.name == 'time-matched' or child.name.startswith('step-'))))
    if len(retained) != len(checkpoints):
        raise RuntimeError(f'Formal OPD must retain exactly {len(checkpoints)} checkpoints, found {len(retained)}: {retained}')
    if 'final' not in retained:
        raise RuntimeError('Formal OPD checkpoint retention lacks final')
    endpoint = str(time_matched.get('endpoint', ''))
    if endpoint not in {'final', 'time-matched'}:
        raise RuntimeError('Formal OPD lacks an equal-time endpoint')
    if endpoint == 'time-matched' and 'time-matched' not in retained:
        raise RuntimeError('Formal OPD checkpoint retention lacks time-matched')
    _write_json(output_dir / 'CHECKPOINT_RETENTION.json', {'version': 1, 'retained_count': len(retained), 'retained': retained, 'time_matched': dict(time_matched)})

def evenly_spaced_checkpoint_steps(total_steps: int, checkpoint_count: int) -> tuple[int, ...]:
    """Return exactly ``checkpoint_count`` progress-aligned saves, including final."""
    if total_steps <= 0:
        raise ValueError('total_steps must be positive')
    if not 1 <= checkpoint_count <= total_steps:
        raise ValueError('checkpoint_count must be in [1, total_steps]')
    steps = tuple((math.ceil(total_steps * index / checkpoint_count) for index in range(1, checkpoint_count + 1)))
    if len(set(steps)) != checkpoint_count or steps[-1] != total_steps:
        raise RuntimeError('Unable to construct distinct progress-aligned checkpoints')
    return steps
