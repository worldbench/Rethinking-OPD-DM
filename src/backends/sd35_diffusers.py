"""Stable Diffusion 3.5 backend for all built-in OPD methods.

This adapter intentionally exposes trajectory states and transition statistics;
method-specific losses remain in ``src.methods``.
"""
from __future__ import annotations
import hashlib
import json
import math
import random
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any
import torch
from src.backends.base import OPDBackend
from src.backends.edit_conditioning import assert_state_sample_binding, is_teacher_bundle, load_teacher_bundle_lora, load_teacher_bundle_lora_average, pack_opd_edit_condition, prompt_record_mode, prompt_record_row, prompt_record_signature, student_initialization_sources, validate_fused_rl_bundle, validate_teacher_bundle, validate_teacher_edit_adapter
from src.backends.model_io import collect_trainable_parameters, load_checkpoint_into_model, resolve_dtype
from src.backends.representations import forward_with_representations
from src.data import PromptRecord
from src.schedulers.flow_sde import flow_sde_step
from src.state import FieldPrediction, TrajectoryState
from src.teacher.edit_conditioning import SD35EditTransformer, edit_adapter_state_dict, encode_edit_condition, load_edit_adapter, load_edit_adapter_average, save_edit_adapter
from src.teacher.images import i2i_generation_geometry, prepare_generation_sample
from src.teacher.prompting import budget_edit_prompt
_DEFAULT_DISTRIBUTED_TIMEOUT_SECONDS = 600.0
_DEFAULT_SD35_LORA_TARGETS = (
    'to_q',
    'to_k',
    'to_v',
    'to_out.0',
    'add_q_proj',
    'add_k_proj',
    'add_v_proj',
    'to_add_out',
)

def _distributed_timeout_seconds(options: Mapping[str, Any]) -> float:
    raw_value = options.get('distributed_timeout_seconds', _DEFAULT_DISTRIBUTED_TIMEOUT_SECONDS)
    try:
        seconds = float(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError('distributed_timeout_seconds must be a positive finite number') from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('distributed_timeout_seconds must be a positive finite number')
    return seconds

def _build_accelerator(*, mixed_precision: str, timeout_seconds: float):
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
    ddp = DistributedDataParallelKwargs(find_unused_parameters=True)
    process_group = InitProcessGroupKwargs(timeout=timedelta(seconds=timeout_seconds))
    return Accelerator(mixed_precision=mixed_precision, kwargs_handlers=[ddp, process_group])

def _resolve_teacher_guidance_scale(teacher_config: Mapping[str, Any], training_override: float | None, student_guidance: float) -> float:
    """Honor the formal training-level CFG override before teacher fallbacks."""
    if training_override is not None:
        return float(training_override)
    teacher_guidance = teacher_config.get('guidance_scale')
    return float(student_guidance if teacher_guidance is None else teacher_guidance)

def _cpu_snapshot_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _cpu_snapshot_tree(item) for (key, item) in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple((_cpu_snapshot_tree(item) for item in value))
    return value

class SD35DiffusersBackend(OPDBackend):
    """Single-node Accelerate backend for SD3.5 flow models."""

    def __init__(self, options: Mapping[str, Any]):
        self._options = dict(options)
        self._model_path = str(self._required('pretrained_model'))
        self._teachers_config = tuple(self._options.get('teachers', ()))
        self._rollout_steps = int(self._options.get('rollout_steps', 10))
        self._resolution = int(self._options.get('resolution', 512))
        self._mixed_precision = str(self._options.get('mixed_precision', 'bf16'))
        self._distributed_timeout_seconds = _distributed_timeout_seconds(self._options)
        self._dtype = resolve_dtype(self._mixed_precision)
        self._dynamics = str(self._options.get('dynamics', 'ode')).lower()
        self._noise_level = float(self._options.get('noise_level', 0.0))
        self._student_guidance = float(self._options.get('student_guidance_scale', self._options.get('guidance_scale', 1.0)))
        self._teacher_guidance_scale = self._options.get('teacher_guidance_scale')
        if self._teacher_guidance_scale is not None:
            self._teacher_guidance_scale = float(self._teacher_guidance_scale)
        self._max_references = int(self._options.get('max_references', 10))
        self._representation_layers = tuple(sorted({int(index) for index in self._options.get('representation_layers', ())}))
        self._output_dir = Path(str(self._required('output_dir')))
        self._accelerator = None
        self._pipe = None
        self._student = None
        self._optimizer = None
        self._route_optimizers: dict[str, Any] = {}
        self._route_update_counts = {'T2I-GENERAL': 0, 'I2I-GENERAL': 0}
        self._trainable_params: tuple[torch.nn.Parameter, ...] = ()
        self._teachers: dict[str, torch.nn.Module] = {}
        self._teacher_guidance: dict[str, float] = {}
        self._generator: torch.Generator | None = None
        self._vae_on_device = False
        self._student_source_card: dict[str, Any] | None = None
        method_options = self._options.get('method_options') or {}
        self._active_student_route: tuple[str, bool, bool] | None = None

    def prepare(self) -> None:
        self._validate_options()
        from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline
        from peft import LoraConfig, PeftModel
        self._accelerator = _build_accelerator(mixed_precision=self._mixed_precision, timeout_seconds=self._distributed_timeout_seconds)
        device = self._accelerator.device
        self._generator = torch.Generator(device=device).manual_seed(int(self._options.get('seed', 2026)) + self._accelerator.process_index)
        pipeline_options: dict[str, Any] = {'torch_dtype': self._dtype}
        if not bool(self._options.get('load_t5', True)):
            pipeline_options = {**pipeline_options, 'text_encoder_3': None, 'tokenizer_3': None}
        self._pipe = StableDiffusion3Pipeline.from_pretrained(self._model_path, **pipeline_options)
        student = self._pipe.transformer
        student.requires_grad_(False)
        student_sources = student_initialization_sources(self._options)
        student_merge = str(self._options.get('student_lora_merge', 'mean' if len(student_sources) > 1 else 'fused_dual')).lower()
        student_card = None
        student_cards: tuple[dict[str, Any], ...] = ()
        if student_sources and student_merge == 'mean':
            if len(student_sources) < 2 or not all((is_teacher_bundle(path) for path in student_sources)):
                raise ValueError('student_lora_merge=mean requires at least two teacher bundles')
            rank = int(self._options.get('lora_rank', 32))
            alpha = int(self._options.get('lora_alpha', 64))
            targets = self._options.get('lora_target_modules') or _DEFAULT_SD35_LORA_TARGETS
            student.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(targets), init_lora_weights='gaussian'))
            student_cards = load_teacher_bundle_lora_average(student, student_sources, backbone='sd35', target_rank=rank, target_alpha=alpha)
        elif student_sources and student_merge in {'fused_dual', 'single'}:
            if len(student_sources) != 1:
                raise ValueError(f'student_lora_merge={student_merge} accepts exactly one bundle')
            student_lora = student_sources[0]
            if is_teacher_bundle(student_lora):
                rank = int(self._options.get('lora_rank', 32))
                alpha = int(self._options.get('lora_alpha', 64))
                targets = self._options.get('lora_target_modules') or _DEFAULT_SD35_LORA_TARGETS
                student.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(targets), init_lora_weights='gaussian'))
                student_card = load_teacher_bundle_lora(student, student_lora, backbone='sd35', target_rank=rank, target_alpha=alpha)
                if bool(self._options.get('require_fused_dual_lora', False)):
                    validate_fused_rl_bundle(student_card, student_lora)
            else:
                student = PeftModel.from_pretrained(student, str(student_lora), is_trainable=True)
        else:
            if student_sources:
                raise ValueError('student_lora_merge must be fused_dual, single, or mean')
            rank = int(self._options.get('lora_rank', 32))
            alpha = int(self._options.get('lora_alpha', 64))
            targets = self._options.get('lora_target_modules') or _DEFAULT_SD35_LORA_TARGETS
            student.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(targets), init_lora_weights='gaussian'))
        student = SD35EditTransformer(student, max_references=self._max_references)
        student_edit_adapter = self._edit_adapter_path(self._options.get('student_edit_adapter'), student_sources[0] if len(student_sources) == 1 else None)
        if student_cards:
            for (path, card) in zip(student_sources, student_cards):
                if bool(self._options.get('require_fused_dual_lora', False)):
                    validate_fused_rl_bundle(card, path)
            if any((str(card.get('input_mode', 't2i')).lower() != 't2i' for card in student_cards)):
                student_edit_adapters = [validate_teacher_edit_adapter(path, card) for (path, card) in zip(student_sources, student_cards)]
                load_edit_adapter_average(student, tuple(student_edit_adapters))
            self._student_source_card = dict(student_cards[0])
            self._student_source_card['opd_initialization'] = {'sources': list(student_sources), 'strategy': 'equal_mean_of_fused_dual_lora_bundles', 'target_rank': rank, 'target_alpha': alpha, 'rank_reduction': 'effective_update_svd'}
        elif student_card is not None:
            if str(student_card.get('input_mode', 't2i')).lower() != 't2i':
                student_edit_adapter = validate_teacher_edit_adapter(student_sources[0], student_card)
            self._student_source_card = dict(student_card)
            self._student_source_card['opd_initialization'] = {'sources': list(student_sources), 'strategy': 'fused_dual_lora_bundle' if student_merge == 'fused_dual' else 'single_lora_bundle', 'target_rank': rank, 'target_alpha': alpha, 'rank_reduction': 'effective_update_svd'}
        if student_edit_adapter is not None:
            load_edit_adapter(student, student_edit_adapter)
        if bool(self._options.get('gradient_checkpointing', True)):
            student.enable_gradient_checkpointing()
        self._freeze_stage2_parameters(student)
        for encoder in (self._pipe.text_encoder, self._pipe.text_encoder_2, self._pipe.text_encoder_3):
            if encoder is not None:
                encoder.requires_grad_(False).eval().to(device)
        if self._pipe.vae is not None:
            self._pipe.vae.requires_grad_(False).eval().to('cpu')
        self._teachers = {}
        self._teacher_guidance = {}
        for config in self._teachers_config:
            name = str(config['name'])
            checkpoint = config.get('base_ckpt')
            bundle = config.get('teacher_bundle') or config.get('bundle')
            if bundle is None and is_teacher_bundle(checkpoint):
                (bundle, checkpoint) = (checkpoint, None)
            lora_path = config.get('lora_dir') or config.get('lora_path') or bundle
            if lora_path is not None and is_teacher_bundle(lora_path):
                bundle = lora_path
            if checkpoint and Path(str(checkpoint)).is_dir():
                try:
                    teacher = SD3Transformer2DModel.from_pretrained(str(checkpoint), torch_dtype=self._dtype)
                except (OSError, ValueError):
                    teacher = SD3Transformer2DModel.from_pretrained(str(checkpoint), subfolder='transformer', torch_dtype=self._dtype)
            else:
                teacher = SD3Transformer2DModel.from_pretrained(self._model_path, subfolder='transformer', torch_dtype=self._dtype)
                if checkpoint:
                    load_checkpoint_into_model(teacher, str(checkpoint))
            if lora_path:
                if bundle is not None:
                    rank = int(config.get('lora_rank', self._options.get('lora_rank', 32)))
                    alpha = int(config.get('lora_alpha', self._options.get('lora_alpha', 64)))
                    targets = config.get('lora_target_modules') or self._options.get('lora_target_modules') or _DEFAULT_SD35_LORA_TARGETS
                    teacher.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(targets), init_lora_weights='gaussian'))
                    load_teacher_bundle_lora(teacher, bundle, backbone='sd35')
                else:
                    teacher = PeftModel.from_pretrained(teacher, str(lora_path), is_trainable=False).merge_and_unload()
            teacher = SD35EditTransformer(teacher, max_references=self._max_references)
            teacher_edit_adapter = self._edit_adapter_path(config.get('edit_adapter') or config.get('edit_adapter_path'), bundle or lora_path or checkpoint)
            if bundle is not None:
                card = validate_teacher_bundle(bundle, backbone='sd35')
                if str(card.get('input_mode', 't2i')).lower() != 't2i':
                    teacher_edit_adapter = validate_teacher_edit_adapter(bundle, card)
            if teacher_edit_adapter is not None:
                load_edit_adapter(teacher, teacher_edit_adapter)
            self._teachers[name] = teacher.to(device).eval().requires_grad_(False)
            self._teacher_guidance[name] = _resolve_teacher_guidance_scale(config, self._teacher_guidance_scale, self._student_guidance)
        self._trainable_params = collect_trainable_parameters(student, promote_to_fp32=self._mixed_precision.lower() in {'fp16', 'float16'})
        if not self._trainable_params:
            raise RuntimeError('SD35 student has no trainable parameters')
        method_options = self._options.get('method_options') or {}
        optimizer_options = {'lr': float(self._options.get('learning_rate', 0.0001)), 'weight_decay': float(self._options.get('weight_decay', 0.0))}
        self._optimizer = torch.optim.AdamW(self._trainable_params, **optimizer_options)
        (self._student, self._optimizer) = self._accelerator.prepare(student, self._optimizer)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def rollout_steps(self) -> int:
        return int(self._rollout_steps)

    def prefix_rollout(self, sample: PromptRecord, max_state_index: int) -> tuple[TrajectoryState, ...]:
        if not 0 <= int(max_state_index) < self._rollout_steps:
            raise ValueError('max_state_index must index a state of the full rollout')
        return self.rollout(sample, _state_count=int(max_state_index) + 1)

    @torch.no_grad()
    def rollout(self, sample: PromptRecord, _state_count: int | None=None) -> tuple[TrajectoryState, ...]:
        state_count = self._rollout_steps if _state_count is None else int(_state_count)
        self._activate_student_route(sample.route, step_index=0)
        row = prompt_record_row(sample)
        geometry = i2i_generation_geometry(row)
        (height, width) = geometry.model_height_width if geometry is not None else (self._resolution, self._resolution)
        (batch, encoded) = self._encode_conditions(sample)
        embeds = self._encode_prompt(sample.prompt, batch=batch)
        scheduler = self._pipe.scheduler
        scheduler.set_timesteps(self._rollout_steps, device=self._accelerator.device)
        timesteps = scheduler.timesteps
        sigmas = scheduler.sigmas.to(self._accelerator.device)
        raw_student = self._accelerator.unwrap_model(self._student)
        in_channels = int(raw_student.config.in_channels)
        latents = torch.randn((1, in_channels, height // int(getattr(self._pipe, 'vae_scale_factor', 8)), width // int(getattr(self._pipe, 'vae_scale_factor', 8))), device=self._accelerator.device, dtype=self._dtype, generator=self._generator)
        if batch is not None and encoded is not None:
            packed = pack_opd_edit_condition(batch, encoded, latents, backbone='sd35', patch_size=int(raw_student.config.patch_size))
            embeds = {**embeds, 'condition_latents': packed.condition_latents, 'image_noise_mask': packed.image_noise_mask, 'token_offsets': packed.token_offsets}
        embeds['condition_signature'] = prompt_record_signature(sample)
        states: list[TrajectoryState] = []
        for index in range(state_count):
            self._activate_student_route(sample.route, step_index=index)
            sigma = sigmas[index].float()
            sigma_next = sigmas[index + 1].float()
            delta_t = float((sigma_next - sigma).item())
            velocity = self._velocity(raw_student, latents, timesteps[index], embeds, self._student_guidance)
            if self._dynamics == 'flow_sde':
                transition = flow_sde_step(velocity, latents, sigma, sigma_next, self._noise_level, sigma_max_fallback=sigmas[min(1, len(sigmas) - 1)], generator=self._generator)
                next_latents = transition.sample
                variance = transition.variance
                extras = {**embeds, 'sigma': sigma, 'sigma_next': sigma_next, 'sigma_max_fallback': sigmas[min(1, len(sigmas) - 1)], 'old_log_prob': transition.log_prob.detach(), 'old_transition_mean': transition.mean.detach(), 'noise_scale_squared': transition.noise_scale_squared.detach()}
            else:
                next_latents = (latents + delta_t * velocity).to(self._dtype)
                variance = None
                extras = {**embeds, 'sigma': sigma, 'sigma_next': sigma_next, 'sigma_max_fallback': sigmas[min(1, len(sigmas) - 1)], 'old_log_prob': torch.zeros(latents.shape[0], device=latents.device), 'old_transition_mean': next_latents.detach(), 'noise_scale_squared': None}
            states.append(TrajectoryState(latents=latents.detach().clone(), next_latents=next_latents.detach().clone(), timestep=timesteps[index].detach().clone(), step_index=index, delta_t=delta_t, transition_variance=variance, extras=extras))
            latents = next_latents
        return tuple(states)

    def student_field(self, state: TrajectoryState, sample: PromptRecord) -> FieldPrediction:
        assert_state_sample_binding(state.extras, sample)
        self._activate_student_route(sample.route, step_index=state.step_index)
        (velocity, representations) = self._field_velocity(self._student, state.latents, state.timestep, state.extras, self._student_guidance)
        return self._prediction(velocity, state, representations)

    def _activate_student_route(self, route: str, *, step_index: int) -> None:
        return
        if route not in {'T2I-GENERAL', 'I2I-GENERAL'}:
            raise ValueError(f'unsupported private-LoRA route: {route}')
        if not 0 <= step_index < self._rollout_steps:
            raise ValueError('private-LoRA step index is outside the rollout')
        use_private = route == 'I2I-GENERAL' and True
        use_temporal_early = False
        state = (route, use_private, use_temporal_early)
        if self._active_student_route == state:
            return
        raw = self._accelerator.unwrap_model(self._student)
        if use_temporal_early:
            pass
        self._freeze_stage2_parameters(raw)
        self._active_student_route = state

    def _freeze_stage2_parameters(self, student: torch.nn.Module) -> None:
        return
        default_count = private_count = edit_count = 0
        for (name, parameter) in student.named_parameters():
            if name in {'segment_embedding', 'reference_index_embedding'}:
                parameter.requires_grad_(False)
                parameter.grad = None
                edit_count += 1
        if edit_count != 2:
            raise RuntimeError('stage-two parameter freeze did not find both edit embeddings')

    def teacher_field(self, teacher: str, state: TrajectoryState, sample: PromptRecord) -> FieldPrediction:
        assert_state_sample_binding(state.extras, sample)
        if teacher not in self._teachers:
            raise KeyError(f'Unknown SD35 teacher {teacher!r}')
        with torch.no_grad():
            (velocity, representations) = self._field_velocity(self._teachers[teacher], state.latents, state.timestep, state.extras, self._teacher_guidance[teacher])
        return self._prediction(velocity.detach(), state, representations)

    def prediction_from_velocity(self, velocity: torch.Tensor, state: TrajectoryState, representations: Mapping[str, torch.Tensor] | None=None) -> FieldPrediction:
        return self._prediction(velocity.detach(), state, representations)

    def backward(self, loss: torch.Tensor) -> None:
        self._accelerator.backward(loss)

    def optimizer_step(self) -> None:
        clip = float(self._options.get('gradient_clip', 1.0))
        if clip > 0:
            self._accelerator.clip_grad_norm_(self._trainable_params, clip)
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)

    def _optimizer_training_state(self) -> dict[str, Any]:
        return {'optimizer': self._optimizer.state_dict()}

    def _restore_optimizer_training_state(self, state: Mapping[str, Any]) -> None:
        self._optimizer.load_state_dict(state['optimizer'])
        return
        optimizer_states = state.get('route_optimizers')
        update_counts = state.get('route_update_counts')
        if not isinstance(optimizer_states, Mapping) or set(optimizer_states) != set(self._route_optimizers):
            raise ValueError('Formal OPD resume lacks both route-local AdamW states')
        if not isinstance(update_counts, Mapping) or set(update_counts) != set(self._route_optimizers):
            raise ValueError('Formal OPD resume lacks both route update counts')
        if any((type(count) is not int or count < 0 for count in update_counts.values())):
            raise ValueError('Formal OPD route update count is invalid')
        if sum(update_counts.values()) != int(state['step']):
            raise ValueError('Formal OPD route update counts do not match checkpoint')
        for (route, optimizer) in self._route_optimizers.items():
            optimizer.load_state_dict(optimizer_states[route])
            self._route_update_counts[route] = update_counts[route]

    @property
    def process_index(self) -> int:
        return int(self._accelerator.process_index) if self._accelerator is not None else 0

    @property
    def num_processes(self) -> int:
        return int(self._accelerator.num_processes) if self._accelerator is not None else 1

    @property
    def is_main_process(self) -> bool:
        return bool(self._accelerator.is_main_process) if self._accelerator is not None else True

    def gradient_sync_context(self, *, sync: bool):
        if self._accelerator is None or sync:
            from contextlib import nullcontext
            return nullcontext()
        return self._accelerator.no_sync(self._student)

    def wait_for_everyone(self) -> None:
        if self._accelerator is not None:
            self._accelerator.wait_for_everyone()

    def synchronize_training(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(self._accelerator.device)

    def max_training_seconds(self, seconds: float) -> float:
        if self.num_processes <= 1:
            return float(seconds)
        import torch.distributed as dist
        value = torch.tensor(float(seconds), dtype=torch.float64, device=self._accelerator.device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return float(value.item())

    def training_hardware(self):
        model = torch.cuda.get_device_name(self._accelerator.device) if torch.cuda.is_available() else None
        return {'gpu_count': self.num_processes, 'gpu_model': model}

    def capture_training_snapshot(self) -> dict[str, Any]:
        """Retain a completed update in CPU memory without changing live training."""
        from peft.utils import get_peft_model_state_dict
        snapshot = {'local_state': self._capture_rank_rng_state()}
        if self.is_main_process:
            student = self._accelerator.unwrap_model(self._student)
            snapshot.update({'lora': _cpu_snapshot_tree(get_peft_model_state_dict(student.base, adapter_name='default')), 'edit_adapter': _cpu_snapshot_tree(edit_adapter_state_dict(student)), 'optimizer': _cpu_snapshot_tree(self._optimizer_training_state())})
        return snapshot

    def _capture_rank_rng_state(self) -> dict[str, Any]:
        return {'process_index': self.process_index, 'generator_state': self._generator.get_state().cpu().clone(), 'python_rng_state': random.getstate(), 'torch_rng_state': torch.get_rng_state().clone(), 'cuda_rng_state': torch.cuda.get_rng_state(self._accelerator.device).cpu().clone() if torch.cuda.is_available() else None}

    def save(self, step: int, *, final: bool=False, checkpoint_name: str | None=None, training_state=None, captured_snapshot=None) -> None:
        from diffusers import StableDiffusion3Pipeline
        from peft.utils import get_peft_model_state_dict
        self._accelerator.wait_for_everyone()
        local_state = self._capture_rank_rng_state() if captured_snapshot is None else captured_snapshot['local_state']
        if int(local_state['process_index']) != self.process_index:
            raise ValueError('Captured checkpoint RNG belongs to another rank')
        if self.num_processes > 1:
            import torch.distributed as dist
            rank_states: list[dict[str, Any] | None] = [None] * self.num_processes
            dist.all_gather_object(rank_states, local_state)
        else:
            rank_states = [local_state]
        if not self._accelerator.is_main_process:
            return
        if final and checkpoint_name is not None:
            raise ValueError('A final checkpoint cannot have a custom name')
        output = self._output_dir / ('final' if final else checkpoint_name or f'step-{step}')
        student = self._accelerator.unwrap_model(self._student)
        output.mkdir(parents=True, exist_ok=True)
        StableDiffusion3Pipeline.save_lora_weights(output, transformer_lora_layers=captured_snapshot['lora'] if captured_snapshot is not None else get_peft_model_state_dict(student.base, adapter_name='default'))
        private_sha = None
        frozen_init_sha = None
        if captured_snapshot is None:
            edit_sha = save_edit_adapter(student, output / 'EDIT_ADAPTER.safetensors')
        else:
            from safetensors.torch import save_file
            edit_path = output / 'EDIT_ADAPTER.safetensors'
            save_file(captured_snapshot['edit_adapter'], str(edit_path))
            edit_sha = hashlib.sha256(edit_path.read_bytes()).hexdigest()
        lora_path = output / 'pytorch_lora_weights.safetensors'
        if not lora_path.is_file():
            raise FileNotFoundError(lora_path)
        state_path = output / 'TRAINING_STATE.pt'
        state_payload = {'version': 1, 'step': step, 'world_size': self.num_processes, 'rank_states': [state for state in rank_states if state is not None], 'engine': dict(training_state or {})}
        state_payload.update(self._optimizer_training_state() if captured_snapshot is None else captured_snapshot['optimizer'])
        torch.save(state_payload, state_path)
        source = dict(self._student_source_card or {})
        source_judge_rl = source.pop('judge_rl', None)
        source['input_mode'] = str(self._options.get('input_mode', 't2i'))
        if self._options.get('checkpoint_route') not in (None, ''):
            source['route'] = str(self._options['checkpoint_route'])
        current_rank = int(self._options.get('lora_rank', 32))
        current_alpha = int(self._options.get('lora_alpha', 64))
        if current_rank <= 0 or current_alpha <= 0:
            raise ValueError('OPD checkpoint adapter rank and alpha must be positive')
        initialization_sources = list(student_initialization_sources(self._options))
        raw_initialization = source.get('opd_initialization')
        if raw_initialization is not None and (not isinstance(raw_initialization, Mapping)):
            raise TypeError('OPD initialization provenance must be a mapping')
        initialization = dict(raw_initialization or {})
        if initialization_sources:
            initialization['sources'] = initialization_sources
        else:
            initialization.setdefault('sources', [])
        initialization.setdefault('strategy', str(self._options.get('student_lora_merge', 'fresh')))
        initialization.update(target_rank=current_rank, target_alpha=current_alpha)
        source['opd_initialization'] = initialization
        opd = {'method': str(self._options.get('method_name', '')), 'method_options': dict(self._options.get('method_options') or {}), 'query_bias': str((self._options.get('method_options') or {}).get('query_bias', 'low_t')), 'roles': dict(self._options.get('role_contract') or {}), 'run_contract': dict(self._options.get('run_contract') or {}), 'data_contract': dict(self._options.get('data_contract') or {}), 'student_initialization': {'strategy': str(self._options.get('student_lora_merge', 'fresh')), 'sources': initialization_sources, 'require_fused_dual_lora': bool(self._options.get('require_fused_dual_lora', False))}, 'current_adapter': {'rank': current_rank, 'alpha': current_alpha}, 'rollout_steps': self._rollout_steps, 'guidance_scale': self._student_guidance, 'guidance_contract': {'student_scale': self._student_guidance, 'teacher_default_override': self._teacher_guidance_scale, 'teacher_scales': dict(self._teacher_guidance)}, 'final': final}
        if source_judge_rl is not None:
            opd['initialization_provenance'] = {'sources': list(initialization.get('sources', ())), 'judge_rl': source_judge_rl}
        source.update({'format': 'rethinkopd-task-teacher-lora-v3', 'backbone': 'sd35', 'base_model': self._model_path, 'seed': int(self._options.get('seed', 2026)), 'step': step, 'artifacts': {'lora_sha256': hashlib.sha256(lora_path.read_bytes()).hexdigest(), 'edit_adapter_sha256': edit_sha, 'training_state_sha256': hashlib.sha256(state_path.read_bytes()).hexdigest(), **({} if private_sha else {}), **({} if frozen_init_sha else {})}, 'opd': opd})
        (output / 'TEACHER_CARD.json').write_text(json.dumps(source, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    def resume(self, checkpoint: str) -> Mapping[str, Any]:
        root = Path(checkpoint)
        card = validate_teacher_bundle(root, backbone='sd35')
        state_path = root / 'TRAINING_STATE.pt'
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        expected_state_sha = (card.get('artifacts') or {}).get('training_state_sha256')
        actual_state_sha = hashlib.sha256(state_path.read_bytes()).hexdigest()
        if expected_state_sha != actual_state_sha:
            raise ValueError('Formal OPD training-state hash mismatch')
        raw = self._accelerator.unwrap_model(self._student)
        load_teacher_bundle_lora(raw.base, root, backbone='sd35')
        adapter = validate_teacher_edit_adapter(root, card)
        load_edit_adapter(raw, adapter)
        self._freeze_stage2_parameters(raw)
        try:
            state = torch.load(state_path, map_location='cpu', weights_only=False)
        except TypeError:
            state = torch.load(state_path, map_location='cpu')
        expected_version = 1
        if state.get('version') != expected_version:
            raise ValueError('Unsupported formal OPD training-state version')
        if int(state.get('world_size', -1)) != self.num_processes:
            raise ValueError('Formal OPD resume requires the original world size')
        if int(state.get('step', -1)) <= 0:
            raise ValueError('Formal OPD resume checkpoint has an invalid step')
        rank_states = state.get('rank_states')
        if not isinstance(rank_states, list) or len(rank_states) != self.num_processes:
            raise ValueError('Formal OPD checkpoint lacks one RNG state per rank')
        local = rank_states[self.process_index]
        if int(local.get('process_index', -1)) != self.process_index:
            raise ValueError('Formal OPD rank-state order is invalid')
        self._restore_optimizer_training_state(state)
        projector_state = state.get('gradient_projector')
        if projector_state is not None:
            raise ValueError('Formal OPD resume has unexpected route-gradient projection state')
        self._generator.set_state(local['generator_state'])
        random.setstate(local['python_rng_state'])
        torch.set_rng_state(local['torch_rng_state'])
        if torch.cuda.is_available() and local.get('cuda_rng_state') is not None:
            torch.cuda.set_rng_state(local['cuda_rng_state'], device=self._accelerator.device)
        return dict(state.get('engine') or {})

    def close(self) -> None:
        self._teachers = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _encode_prompt(self, prompt: str, *, batch=None) -> dict[str, torch.Tensor | None]:
        prompts = (prompt, prompt, prompt)
        if batch is not None:
            if self._pipe.tokenizer_3 is None:
                raise RuntimeError('Conditioned SD3.5 OPD requires the T5 tokenizer')
            budget = budget_edit_prompt(batch.instruction, batch.reference_roles, ((self._pipe.tokenizer, 75), (self._pipe.tokenizer_2, 75), (self._pipe.tokenizer_3, int(self._options.get('max_sequence_length', 256)) - 1)))
            prompts = budget.encoder_texts
        do_cfg = self._student_guidance != 1.0 or any((scale != 1.0 for scale in self._teacher_guidance.values()))
        (positive, negative, pooled, negative_pooled) = self._pipe.encode_prompt(prompt=[prompts[0]], prompt_2=[prompts[1]], prompt_3=[prompts[2]], negative_prompt=[''], negative_prompt_2=[''], negative_prompt_3=[''], device=self._accelerator.device, num_images_per_prompt=1, do_classifier_free_guidance=do_cfg, max_sequence_length=int(self._options.get('max_sequence_length', 256)))
        return {'prompt_embeds': positive.to(self._dtype), 'negative_prompt_embeds': negative.to(self._dtype) if negative is not None else None, 'pooled': pooled.to(self._dtype), 'negative_pooled': negative_pooled.to(self._dtype) if negative_pooled is not None else None}

    @torch.no_grad()
    def _encode_conditions(self, sample: PromptRecord):
        if prompt_record_mode(sample) == 't2i':
            return (None, None)
        if not self._vae_on_device:
            self._pipe.vae.to(self._accelerator.device)
            self._vae_on_device = True
        batch = prepare_generation_sample(prompt_record_row(sample), self._resolution, self._max_references)
        encoded = encode_edit_condition(self._pipe.vae, batch, device=self._accelerator.device, dtype=self._dtype, target_sample=False)
        return (batch, encoded)

    def _velocity(self, model, latents, timestep, embeds, guidance_scale: float, *, capture_representations: bool=False):
        positive = embeds['prompt_embeds']
        pooled = embeds['pooled']
        conditions = tuple(embeds.get('condition_latents') or ())
        if guidance_scale != 1.0:
            negative = embeds.get('negative_prompt_embeds')
            negative_pooled = embeds.get('negative_pooled')
            if negative is None or negative_pooled is None:
                raise ValueError('CFG requires negative prompt embeddings')
            model_latents = torch.cat([latents, latents])
            model_embeds = torch.cat([negative, positive])
            model_pooled = torch.cat([negative_pooled, pooled])
            model_conditions = tuple((torch.cat([latent, latent]) for latent in conditions))
        else:
            model_latents = latents
            model_embeds = positive
            model_pooled = pooled
            model_conditions = conditions
        batch = model_latents.shape[0]
        model_timestep = timestep.reshape(1).expand(batch).to(model_latents.device)
        representation_model = model.base if isinstance(model, SD35EditTransformer) else model
        (result, representations) = forward_with_representations(representation_model, self._representation_layers if capture_representations else (), lambda : model(hidden_states=model_latents.to(self._dtype), timestep=model_timestep, encoder_hidden_states=model_embeds, pooled_projections=model_pooled, condition_latents=model_conditions, return_dict=False), output_selector=lambda output: output[1])
        output = result[0]
        if guidance_scale == 1.0:
            return (output, representations) if capture_representations else output
        (unconditional, conditional) = output.chunk(2)
        guided_output = unconditional + guidance_scale * (conditional - unconditional)
        if not capture_representations:
            return guided_output
        guided_representations = {}
        for (key, representation) in representations.items():
            (unconditional_representation, conditional_representation) = representation.chunk(2)
            guided_representations[key] = unconditional_representation + guidance_scale * (conditional_representation - unconditional_representation)
        return (guided_output, guided_representations)

    def _field_velocity(self, model, latents, timestep, embeds, guidance_scale: float):
        if not self._representation_layers:
            return (self._velocity(model, latents, timestep, embeds, guidance_scale), {})
        return self._velocity(model, latents, timestep, embeds, guidance_scale, capture_representations=True)

    def _prediction(self, velocity: torch.Tensor, state: TrajectoryState, representations: Mapping[str, torch.Tensor] | None=None) -> FieldPrediction:
        if self._dynamics == 'flow_sde':
            extras = state.extras or {}
            transition = flow_sde_step(velocity, state.latents, extras['sigma'], extras['sigma_next'], self._noise_level, sigma_max_fallback=extras['sigma_max_fallback'], noise=torch.zeros_like(state.latents))
            return FieldPrediction(velocity=velocity, transition_mean=transition.mean, transition_variance=transition.variance, representations=representations)
        return FieldPrediction(velocity=velocity, transition_mean=state.latents + state.delta_t * velocity, transition_variance=None, representations=representations)

    def _validate_options(self) -> None:
        temporal_source = None
        temporal_progress = None
        if (temporal_source is None) != (temporal_progress is None):
            raise ValueError('temporal rollout source and early max progress must be set together')
        if temporal_source is not None and (not temporal_source.is_dir() or not math.isfinite(float(temporal_progress)) or (not 0.0 < float(temporal_progress) < 1.0) or 0 or False or (str(self._options.get('method_name', '')).lower() != 'diffusionopd') or (self._dynamics != 'ode')):
            raise ValueError('state-aligned temporal rollout requires SD35 ODE DiffusionOPD, one frozen prefix source, and no edit-route LoRA')
        if self._dynamics not in {'ode', 'flow_sde'}:
            raise ValueError('SD35 dynamics must be ode or flow_sde')
        if self._dynamics == 'flow_sde' and self._noise_level <= 0:
            raise ValueError('flow_sde dynamics requires noise_level > 0')
        if not self._teachers_config:
            raise ValueError('SD35 backend requires at least one teacher')
        if not 1 <= self._max_references <= 10:
            raise ValueError('SD35 max_references must be in [1, 10]')

    @staticmethod
    def _edit_adapter_path(explicit, checkpoint) -> Path | None:
        if explicit not in (None, ''):
            path = Path(str(explicit))
            if not path.is_file():
                raise FileNotFoundError(path)
            return path
        if checkpoint not in (None, ''):
            root = Path(str(checkpoint))
            candidate = root / 'EDIT_ADAPTER.safetensors' if root.is_dir() else root.parent / 'EDIT_ADAPTER.safetensors'
            if candidate.is_file():
                return candidate
        return None

    def _required(self, key: str) -> Any:
        value = self._options.get(key)
        if value in (None, ''):
            raise ValueError(f'SD35 backend requires option {key!r}')
        return value
