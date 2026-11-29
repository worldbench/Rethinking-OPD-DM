"""Checkpoint-bound native teacher generation for T2I, I2I, and MI2I."""
from __future__ import annotations
import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import torch
from src.data.manifest import load_records
from src.teacher.config import TeacherConfig
from src.teacher.edit_conditioning import SD35EditTransformer, assert_zimage_omni_capability, encode_edit_condition, encode_zimage_omni_prompt, load_edit_adapter, pack_edit_condition
from src.teacher.images import i2i_generation_geometry, prepare_generation_sample
from src.teacher.lora_checkpoint import checkpoint_lora_hparams
from src.teacher.prompting import budget_edit_prompt
from src.teacher.trainer import TeacherTrainer, _code_sha

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checkpoint_bundle_sha256(checkpoint: str | Path) -> str:
    root = Path(checkpoint)
    files = [root / 'pytorch_lora_weights.safetensors']
    edit = root / 'EDIT_ADAPTER.safetensors'
    if edit.is_file():
        files.append(edit)
    payload = {path.name: _sha256(path) for path in files}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
PredictionOverride = Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None]

@dataclass(frozen=True)
class SamplingContext:
    """Immutable conditioning and schedule state for exact sampler replay.

    A second generator can prepare the same row and evaluate its denoiser on
    the student's live latents without advancing either scheduler.  This is
    the formal E3 one-step-intervention primitive.
    """
    owner_id: int
    backbone: str
    sample_id: str
    generation_seed: int
    row_signature: str
    initial_latents: torch.Tensor
    packed: Any
    timesteps: torch.Tensor
    sigmas: torch.Tensor
    conditioning: Mapping[str, Any]
    conditioning_sha256: str
    use_cfg: bool
    public_sd35_sampling: bool

def _scalar_equal(first: Any, second: Any) -> bool:
    left = torch.as_tensor(first).detach().cpu().reshape(-1)
    right = torch.as_tensor(second).detach().cpu().reshape(-1)
    if left.numel() != 1 or right.numel() != 1:
        return False
    if left.dtype.is_floating_point or right.dtype.is_floating_point:
        return math.isclose(float(left.item()), float(right.item()), rel_tol=0.0, abs_tol=1e-06)
    return int(left.item()) == int(right.item())

def _tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode())
    digest.update(json.dumps(list(tensor.shape), separators=(',', ':')).encode())
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def _conditioning_identity(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {'kind': 'tensor', 'dtype': str(value.dtype), 'shape': list(value.shape), 'sha256': _tensor_sha256(value)}
    if isinstance(value, Mapping):
        return {str(key): _conditioning_identity(item) for (key, item) in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_conditioning_identity(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'unsupported sampling-conditioning value: {type(value).__name__}')

def conditioning_sha256(conditioning: Mapping[str, Any]) -> str:
    """Hash the exact encoded conditioning tensors used by one sampler."""
    return hashlib.sha256(json.dumps(_conditioning_identity(conditioning), ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def _validated_override(override: PredictionOverride | None, *, index: int, timestep: torch.Tensor, sigma: torch.Tensor, latents: torch.Tensor, student_prediction: torch.Tensor) -> torch.Tensor:
    if override is None:
        return student_prediction
    replacement = override(index, timestep, sigma, latents, student_prediction)
    if replacement is None:
        return student_prediction
    if not isinstance(replacement, torch.Tensor):
        raise TypeError('prediction_override must return a tensor or None')
    if replacement.shape != student_prediction.shape:
        raise ValueError(f'prediction_override shape mismatch: {tuple(replacement.shape)} != {tuple(student_prediction.shape)}')
    if replacement.device != student_prediction.device:
        raise ValueError('prediction_override must stay on the student prediction device')
    if not replacement.is_floating_point() or not bool(torch.isfinite(replacement).all()):
        raise ValueError('prediction_override must return finite floating-point values')
    return replacement.to(dtype=student_prediction.dtype)

class TeacherGenerator:

    def __init__(self, config: TeacherConfig, checkpoint: str | Path | None, *, allow_cross_route_checkpoint: bool=False, expected_checkpoint_route: str | None=None, weight_dtype: torch.dtype | None=None, public_sd35_sampling: bool=False):
        self.config = config
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.allow_cross_route_checkpoint = allow_cross_route_checkpoint
        self.expected_checkpoint_route = str(expected_checkpoint_route).upper() if expected_checkpoint_route else None
        if self.expected_checkpoint_route and (not self.allow_cross_route_checkpoint):
            raise ValueError('expected_checkpoint_route requires explicit cross-route loading')
        self.public_sd35_sampling = bool(public_sd35_sampling)
        self.checkpoint_route: str | None = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.weight_dtype = weight_dtype if weight_dtype is not None else torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        if self.weight_dtype not in {torch.float16, torch.bfloat16, torch.float32}:
            raise ValueError('teacher generator weight dtype must be fp16, bf16, or fp32')
        self.pipe = None
        self.transformer = None
        self.vae = None
        self._last_i2i_geometry = None

    def _validate_checkpoint(self) -> None:
        if self.checkpoint is None:
            if self.config.input_mode != 't2i':
                raise ValueError('The original base supports only T2I generation')
            return
        card_path = self.checkpoint / 'TEACHER_CARD.json'
        if not card_path.is_file():
            raise FileNotFoundError(card_path)
        card = json.loads(card_path.read_text(encoding='utf-8'))
        self.checkpoint_route = str(card.get('route') or '')
        if self.allow_cross_route_checkpoint and (not self.expected_checkpoint_route) and (self.config.input_mode != 't2i'):
            raise ValueError('edit cross-route loading requires an explicit expected checkpoint route')
        if self.expected_checkpoint_route and self.checkpoint_route.upper() != self.expected_checkpoint_route:
            raise ValueError(f'Checkpoint route differs from expected_checkpoint_route: {self.checkpoint_route!r} != {self.expected_checkpoint_route!r}')
        expected = {'backbone': self.config.backbone, 'base_model_revision': self.config.pretrained_revision}
        if not self.allow_cross_route_checkpoint:
            expected['route'] = self.config.route
        mismatches = {key: (card.get(key), value) for (key, value) in expected.items() if card.get(key) != value}
        if mismatches:
            raise ValueError(f'Checkpoint/config mismatch: {mismatches}')
        artifacts = card.get('artifacts', {})
        lora = self.checkpoint / 'pytorch_lora_weights.safetensors'
        if artifacts.get('lora_sha256') != _sha256(lora):
            raise ValueError('Checkpoint LoRA hash does not match TEACHER_CARD.json')
        edit = self.checkpoint / 'EDIT_ADAPTER.safetensors'
        if self.config.backbone == 'sd35' and self.config.input_mode != 't2i':
            if not edit.is_file():
                raise FileNotFoundError(edit)
            if artifacts.get('edit_adapter_sha256') != _sha256(edit):
                raise ValueError('Checkpoint edit-adapter hash does not match TEACHER_CARD.json')

    def prepare(self) -> None:
        self._validate_checkpoint()
        if self.config.backbone == 'sd35':
            from diffusers import StableDiffusion3Pipeline
            self.pipe = StableDiffusion3Pipeline.from_pretrained(self.config.pretrained_model, torch_dtype=self.weight_dtype)
        else:
            from diffusers import ZImagePipeline
            self.pipe = ZImagePipeline.from_pretrained(self.config.pretrained_model, torch_dtype=self.weight_dtype)
        self.pipe.to(self.device)
        self.vae = self.pipe.vae.eval()
        base = self.pipe.transformer.eval()
        base.requires_grad_(False)
        if self.checkpoint is None:
            self.transformer = base
            return
        from peft import LoraConfig
        (lora_rank, lora_alpha) = checkpoint_lora_hparams(self.checkpoint, configured_rank=self.config.lora_rank, configured_alpha=self.config.lora_alpha, target_modules=self.config.lora_target_modules, allow_cross_route_checkpoint=self.allow_cross_route_checkpoint)
        base.add_adapter(LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=self.config.lora_dropout, init_lora_weights='gaussian', target_modules=list(self.config.lora_target_modules)))
        TeacherTrainer._load_lora_into_existing_adapter(base, self.checkpoint)
        checkpoint_card = json.loads((self.checkpoint / 'TEACHER_CARD.json').read_text(encoding='utf-8'))
        if self.config.backbone == 'sd35':
            if self.config.input_mode != 't2i':
                self.transformer = SD35EditTransformer(base, max_references=self.config.max_references).to(self.device)
                adapter = self.checkpoint / 'EDIT_ADAPTER.safetensors'
                if not adapter.is_file():
                    raise FileNotFoundError(adapter)
                load_edit_adapter(self.transformer, adapter)
            else:
                self.transformer = base
        else:
            assert_zimage_omni_capability(base)
            self.transformer = base

    @torch.no_grad()
    def generate(self, row: dict[str, Any], *, seed: int=2026, prediction_override: PredictionOverride | None=None):
        return self._decode(self.sample_clean_latents(row, seed=seed, prediction_override=prediction_override))

    @torch.no_grad()
    def sample_clean_latents(self, row: dict[str, Any], *, seed: int=2026, step_observer=None, prediction_override: PredictionOverride | None=None, solver: str='flow', stop_before_index: int | None=None):
        """Sample final clean latents while reusing native edit conditioning.

        DiffusionNFT consumes these final latents and never stores solver trajectories.
        """
        context = self.prepare_sampling_context(row, seed=seed)
        return self.sample_from_context(context, step_observer=step_observer, prediction_override=prediction_override, solver=solver, stop_before_index=stop_before_index)

    @torch.no_grad()
    def sample_from_context(self, context: SamplingContext, *, step_observer=None, prediction_override: PredictionOverride | None=None, solver: str='flow', stop_before_index: int | None=None):
        """Denoise one already prepared, generator-owned sampling context."""
        if context.owner_id != id(self) or context.backbone != self.config.backbone:
            raise ValueError('sampling context belongs to a different generator')
        if stop_before_index is not None and (isinstance(stop_before_index, bool) or not isinstance(stop_before_index, int) or (not 0 <= stop_before_index < len(context.timesteps))):
            raise ValueError('stop_before_index must select one live denoiser step')
        if context.backbone == 'sd35':
            return self._generate_sd35(context, step_observer=step_observer, prediction_override=prediction_override, solver=solver, stop_before_index=stop_before_index)
        if solver != 'flow':
            raise ValueError('Z-Image conditioned generation currently supports only flow')
        return self._generate_zimage(context, step_observer=step_observer, prediction_override=prediction_override, stop_before_index=stop_before_index)

    @torch.no_grad()
    def prepare_sampling_context(self, row: dict[str, Any], *, seed: int=2026) -> SamplingContext:
        """Prepare exact conditioning, initial noise, and schedule without denoising."""
        if self.transformer is None:
            self.prepare()
        if str(row['route']).upper() != self.config.route:
            raise ValueError(f"Manifest route {row['route']} does not match {self.config.route}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError('generation seed must be an integer')
        geometry = i2i_generation_geometry(row)
        self._last_i2i_geometry = geometry
        batch = prepare_generation_sample(row, self.config.inference_resolution, self.config.max_references)
        encoded = encode_edit_condition(self.vae, batch, device=self.device, dtype=self.weight_dtype, target_sample=False)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latent_channels = int(self.pipe.transformer.config['in_channels'] if self.config.backbone == 'sd35' else self.pipe.transformer.in_channels)
        latent_dtype = self.weight_dtype if self.config.backbone == 'sd35' and bool(getattr(self, 'public_sd35_sampling', False)) else torch.float32
        (height, width) = geometry.model_height_width if geometry is not None else (self.config.inference_resolution, self.config.inference_resolution)
        latents = self.pipe.prepare_latents(1, latent_channels, height, width, latent_dtype, self.device, generator, None)
        packed = self._pack(batch, encoded, latents)
        if self.config.backbone == 'sd35':
            (conditioning, timesteps, sigmas, use_cfg) = self._prepare_sd35_conditioning(packed)
        else:
            (conditioning, timesteps, sigmas, use_cfg) = self._prepare_zimage_conditioning(packed, latents)
        signature_payload = {'sample_id': str(row.get('sample_id') or ''), 'route': str(row['route']).upper(), 'prompt_fingerprint': row.get('prompt_fingerprint'), 'prompt': str(row.get('prompt') or row.get('instruction') or ''), 'source_identity': row.get('source_identity'), 'reference_identities': row.get('reference_identities') or [], 'generation_seed': seed, 'backbone': self.config.backbone, 'steps': self.config.inference_steps, 'guidance_scale': self.config.inference_guidance_scale}
        return SamplingContext(owner_id=id(self), backbone=self.config.backbone, sample_id=str(row.get('sample_id') or ''), generation_seed=seed, row_signature=hashlib.sha256(json.dumps(signature_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest(), initial_latents=latents.detach().clone(), packed=packed, timesteps=timesteps, sigmas=sigmas, conditioning=conditioning, conditioning_sha256=conditioning_sha256(conditioning), use_cfg=use_cfg, public_sd35_sampling=bool(getattr(self, 'public_sd35_sampling', False)))

    def _budget_prompt(self, batch):
        if not batch.reference_roles:
            return (batch.instruction, (batch.instruction,) * (3 if self.config.backbone == 'sd35' else 1))
        if self.config.backbone == 'sd35':
            specs = ((self.pipe.tokenizer, 75), (self.pipe.tokenizer_2, 75), (self.pipe.tokenizer_3, self.config.max_sequence_length - 1))
        else:
            specs = ((self.pipe.tokenizer, self.config.max_sequence_length - 32),)
        result = budget_edit_prompt(batch.instruction, batch.reference_roles, specs)
        return (result.text, result.encoder_texts)

    def _pack(self, batch, encoded, latents):
        packed = pack_edit_condition(batch, replace(encoded, target_latent=latents), latents, patch_size=int(self.pipe.transformer.config.patch_size) if self.config.backbone == 'sd35' else 2, sequence_multiple=32 if self.config.backbone == 'zimage' else 1)
        (prompt, variants) = self._budget_prompt(batch)
        return replace(packed, prompt=prompt, prompt_variants=variants)

    def _prepare_sd35_conditioning(self, packed):
        prompts = packed.prompt_variants or (packed.prompt,) * 3
        use_cfg = self.config.inference_guidance_scale > 1.0 if bool(getattr(self, 'public_sd35_sampling', False)) else True
        (prompt_embeds, negative_embeds, pooled, negative_pooled) = self.pipe.encode_prompt(prompt=[prompts[0]], prompt_2=[prompts[1]], prompt_3=[prompts[2]], negative_prompt=[''], negative_prompt_2=[''], negative_prompt_3=[''], device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=use_cfg, max_sequence_length=self.config.max_sequence_length)
        if use_cfg:
            text = torch.cat([negative_embeds, prompt_embeds]).to(self.weight_dtype)
            pooled_text = torch.cat([negative_pooled, pooled]).to(self.weight_dtype)
        else:
            text = prompt_embeds.to(self.weight_dtype)
            pooled_text = pooled.to(self.weight_dtype)
        forward_batch = 2 if use_cfg else 1
        conditions = tuple((latent.repeat(forward_batch, 1, 1, 1) for latent in packed.condition_latents))
        self.pipe.scheduler.set_timesteps(self.config.inference_steps, device=self.device)
        return ({'text': text, 'pooled_text': pooled_text, 'conditions': conditions}, self.pipe.scheduler.timesteps.detach().clone(), self.pipe.scheduler.sigmas.detach().clone(), use_cfg)

    def _prepare_zimage_conditioning(self, packed, latents):
        from diffusers.pipelines.z_image.pipeline_z_image_omni import calculate_shift, get_default_z_image_sigmas, retrieve_timesteps
        count = len(packed.condition_latents)
        if count:
            positive = encode_zimage_omni_prompt(self.pipe, packed.prompt, num_condition_images=count, device=self.device, max_sequence_length=self.config.max_sequence_length)
            negative = encode_zimage_omni_prompt(self.pipe, '', num_condition_images=count, device=self.device, max_sequence_length=self.config.max_sequence_length)
        else:
            (positive, _) = self.pipe.encode_prompt(prompt=[packed.prompt], max_sequence_length=self.config.max_sequence_length)
            (negative, _) = self.pipe.encode_prompt(prompt=[''], max_sequence_length=self.config.max_sequence_length)
        condition_frames = tuple((latent.squeeze(0).unsqueeze(1) for latent in packed.condition_latents))
        image_seq_len = latents.shape[-2] // 2 * (latents.shape[-1] // 2)
        mu = calculate_shift(image_seq_len, self.pipe.scheduler.config.get('base_image_seq_len', 256), self.pipe.scheduler.config.get('max_image_seq_len', 4096), self.pipe.scheduler.config.get('base_shift', 0.5), self.pipe.scheduler.config.get('max_shift', 1.15))
        (timesteps, _) = retrieve_timesteps(self.pipe.scheduler, self.config.inference_steps, self.device, sigmas=get_default_z_image_sigmas(self.config.inference_steps), mu=mu)
        return ({'positive': positive, 'negative': negative, 'condition_frames': condition_frames, 'image_noise_mask': tuple(packed.image_noise_mask)}, timesteps.detach().clone(), self.pipe.scheduler.sigmas.detach().clone(), True)

    @torch.no_grad()
    def predict_guided(self, context: SamplingContext, *, index: int, latents: torch.Tensor, expected_timestep: torch.Tensor | None=None, expected_sigma: torch.Tensor | None=None) -> torch.Tensor:
        """Evaluate this role once on an externally supplied live latent state."""
        if context.owner_id != id(self) or context.backbone != self.config.backbone:
            raise ValueError('sampling context belongs to a different generator')
        if not 0 <= index < len(context.timesteps):
            raise ValueError('prediction index is outside the prepared schedule')
        if tuple(latents.shape) != tuple(context.initial_latents.shape):
            raise ValueError('live latents do not match the prepared sampler geometry')
        timestep = context.timesteps[index]
        sigma = context.sigmas[index]
        expected_model_timestep = (sigma.float() * 1000).to(torch.long) if context.backbone == 'sd35' and context.public_sd35_sampling else timestep
        if expected_timestep is not None and (not _scalar_equal(expected_model_timestep, expected_timestep)):
            raise ValueError('teacher/student timestep schedules differ at intervention')
        if expected_sigma is not None and (not _scalar_equal(sigma, expected_sigma)):
            raise ValueError('teacher/student sigma schedules differ at intervention')
        if context.backbone == 'sd35':
            return self._predict_sd35(context, index=index, latents=latents)
        return self._predict_zimage(context, index=index, latents=latents)

    def _predict_sd35(self, context: SamplingContext, *, index: int, latents: torch.Tensor):
        forward_batch = 2 if context.use_cfg else 1
        timestep = context.timesteps[index]
        timestep_value = (context.sigmas[index].float() * 1000).to(torch.long) if context.public_sd35_sampling else timestep
        transformer_kwargs = {'hidden_states': latents.to(self.weight_dtype).repeat(forward_batch, 1, 1, 1), 'timestep': timestep_value.expand(forward_batch), 'encoder_hidden_states': context.conditioning['text'], 'pooled_projections': context.conditioning['pooled_text'], 'return_dict': False}
        conditions = context.conditioning['conditions']
        if conditions:
            transformer_kwargs['condition_latents'] = conditions
        prediction = self.transformer(**transformer_kwargs)[0]
        if context.use_cfg:
            (unconditional, conditional) = prediction.float().chunk(2)
            return unconditional + self.config.inference_guidance_scale * (conditional - unconditional)
        return prediction.float()

    def _predict_zimage(self, context: SamplingContext, *, index: int, latents: torch.Tensor):
        timestep = context.timesteps[index]
        normalized = ((1000 - timestep) / 1000).expand(2)
        target_frame = latents.to(self.weight_dtype).squeeze(0).unsqueeze(1)
        condition_frames = context.conditioning['condition_frames']
        if condition_frames:
            x = [[*condition_frames, target_frame], [*condition_frames, target_frame]]
            masks = [list(context.conditioning['image_noise_mask']), list(context.conditioning['image_noise_mask'])]
            outputs = self.transformer(x=x, t=normalized, cap_feats=context.conditioning['positive'] + context.conditioning['negative'], siglip_feats=[None, None], image_noise_mask=masks, return_dict=False)[0]
        else:
            outputs = self.transformer([target_frame, target_frame], normalized, context.conditioning['positive'] + context.conditioning['negative'], return_dict=False)[0]
        (conditional, unconditional) = (output.float() for output in outputs)
        guided = unconditional + self.config.inference_guidance_scale * (conditional - unconditional)
        return -guided.unsqueeze(0).squeeze(2)

    def _generate_sd35(self, context: SamplingContext, *, step_observer=None, prediction_override: PredictionOverride | None=None, solver='flow', stop_before_index: int | None=None):
        if solver not in {'flow', 'dpm2'}:
            raise ValueError('SD3.5 solver must be flow or dpm2')
        if solver == 'dpm2':
            from src.rl.dpm2 import DPM2State, dpm2_step
            dpm_state = DPM2State()
        latents = context.initial_latents.detach().clone()
        for (index, timestep) in enumerate(context.timesteps):
            if stop_before_index is not None and index == stop_before_index:
                return latents
            timestep_value = (context.sigmas[index].float() * 1000).to(torch.long) if context.public_sd35_sampling else timestep
            guided = self.predict_guided(context, index=index, latents=latents)
            if step_observer is not None:
                step_observer(index, timestep_value, context.sigmas[index], latents, guided)
            guided = _validated_override(prediction_override, index=index, timestep=timestep_value, sigma=context.sigmas[index], latents=latents, student_prediction=guided)
            if solver == 'dpm2':
                latents = dpm2_step(guided, latents, index=index, sigmas=context.sigmas, state=dpm_state)
            else:
                latents = self.pipe.scheduler.step(guided, timestep, latents, return_dict=False)[0]
        return latents

    def _generate_zimage(self, context: SamplingContext, *, step_observer=None, prediction_override: PredictionOverride | None=None, stop_before_index: int | None=None):
        latents = context.initial_latents.detach().clone()
        for (index, timestep) in enumerate(context.timesteps):
            if stop_before_index is not None and index == stop_before_index:
                return latents
            guided = self.predict_guided(context, index=index, latents=latents)
            if step_observer is not None:
                step_observer(index, timestep, context.sigmas[index], latents, guided)
            guided = _validated_override(prediction_override, index=index, timestep=timestep, sigma=context.sigmas[index], latents=latents, student_prediction=guided)
            latents = self.pipe.scheduler.step(guided, timestep, latents, return_dict=False)[0]
        return latents

    def _decode(self, latents):
        latents = latents.to(self.vae.dtype)
        shift = getattr(self.vae.config, 'shift_factor', 0.0) or 0.0
        latents = latents / self.vae.config.scaling_factor + shift
        image = self.vae.decode(latents, return_dict=False)[0]
        result = self.pipe.image_processor.postprocess(image, output_type='pil')[0]
        if self._last_i2i_geometry is not None:
            result = result.crop(self._last_i2i_geometry.crop_box)
        return result

def generate_manifest(config: TeacherConfig, checkpoint: str | Path | None, manifest: str | Path, output_dir: str | Path, *, system_id: str, max_samples: int | None=None, allow_cross_route_checkpoint: bool=False) -> Path:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    map_path = destination / 'image_map.jsonl'
    existing: dict[tuple[str, int, str], dict[str, Any]] = {}
    if map_path.is_file():
        for row in load_records(map_path):
            existing[str(row['sample_id']), int(row['generation_seed']), str(row['system_id'])] = row
    expected_route = None
    if allow_cross_route_checkpoint and checkpoint is not None:
        expected_route = str(json.loads((Path(checkpoint) / 'TEACHER_CARD.json').read_text())['route'])
    generator = TeacherGenerator(config, checkpoint, allow_cross_route_checkpoint=allow_cross_route_checkpoint,
                                 expected_checkpoint_route=expected_route)
    bundle_sha = checkpoint_bundle_sha256(checkpoint) if checkpoint is not None else hashlib.sha256(json.dumps({'base_model': config.pretrained_model, 'base_model_revision': config.pretrained_revision}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    generation_code_sha = _code_sha()
    rows = load_records(manifest)
    if max_samples is not None:
        rows = rows[:max_samples]
    for row in rows:
        for seed in row.get('generation_seeds', (2026,)):
            key = (str(row['sample_id']), int(seed), system_id)
            prior = existing.get(key)
            if prior and Path(prior['image_path']).is_file() and (prior.get('checkpoint_sha256') == bundle_sha) and (prior.get('config_sha256') == config.sha256) and (prior.get('generation_code_sha256') == generation_code_sha):
                continue
            name = hashlib.sha256(f'{key[0]}:{seed}:{system_id}'.encode()).hexdigest()[:20] + '.png'
            image_path = (destination / 'images' / name).resolve()
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image = generator.generate(row, seed=int(seed))
            image.save(image_path)
            record = {'sample_id': key[0], 'system_id': system_id, 'generation_seed': int(seed), 'image_path': str(image_path), 'checkpoint_sha256': bundle_sha, 'config_sha256': config.sha256, 'generation_code_sha256': generation_code_sha, 'source_checkpoint_route': generator.checkpoint_route, 'cross_route_checkpoint': allow_cross_route_checkpoint}
            existing[key] = record
            partial = map_path.with_suffix(map_path.suffix + '.partial')
            with partial.open('w', encoding='utf-8') as handle:
                for item in sorted(existing.values(), key=lambda value: (value['sample_id'], value['system_id'], value['generation_seed'])):
                    handle.write(json.dumps(item, sort_keys=True) + '\n')
            partial.replace(map_path)
    return map_path
