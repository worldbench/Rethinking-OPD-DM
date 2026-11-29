"""Exact post-RL export into the standard teacher inference bundle."""
from __future__ import annotations
import hashlib
import json
import math
import shutil
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any
import torch
import yaml
from torch import Tensor
from src.teacher.config import TeacherConfig, load_teacher_config
RL_EXPORT_FORMATS = {'nft': 'rethinkopd-diffusionnft-v1', 'opsd': 'rethinkopd-diffusionopsd-v1', 'refl': 'rethinkopd-refl-v1'}

def rl_export_format(algorithm: str) -> str:
    try:
        return RL_EXPORT_FORMATS[algorithm]
    except KeyError as error:
        raise ValueError(f'unsupported RL export algorithm: {algorithm}') from error

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fuse_lora_states(specialist: Mapping[str, Tensor], rl_delta: Mapping[str, Tensor], *, specialist_scale: float=1.0, rl_scale: float=1.0, fused_scale: float=1.0) -> dict[str, Tensor]:
    """Represent two additive LoRAs exactly as one concatenated-rank LoRA."""
    if set(specialist) != set(rl_delta):
        missing = sorted(set(specialist).symmetric_difference(rl_delta))[:8]
        raise ValueError(f'specialist/RL LoRA keys differ: {missing}')
    scales = (float(specialist_scale), float(rl_scale), float(fused_scale))
    if any((not math.isfinite(value) or value <= 0 for value in scales)):
        raise ValueError('LoRA fusion scales must be finite and positive')
    fused: dict[str, Tensor] = {}
    for key in sorted(specialist):
        left = specialist[key].detach().cpu()
        right = rl_delta[key].detach().cpu().to(left)
        if left.ndim != 2 or right.ndim != 2:
            raise ValueError(f'unsupported LoRA tensor for exact fusion: {key} {left.shape}')
        if key.endswith('lora_A.weight'):
            if left.shape[1] != right.shape[1]:
                raise ValueError(f'LoRA A input dimensions differ: {key}')
            fused[key] = torch.cat((left, right), dim=0).contiguous()
        elif key.endswith('lora_B.weight'):
            if left.shape[0] != right.shape[0]:
                raise ValueError(f'LoRA B output dimensions differ: {key}')
            fused[key] = torch.cat((left * (scales[0] / scales[2]), right * (scales[1] / scales[2])), dim=1).contiguous()
        else:
            raise ValueError(f'unsupported PEFT state key for exact fusion: {key}')
    return fused

def assert_live_delta_matches_checkpoint(live: Mapping[str, Tensor], checkpoint: Mapping[str, Tensor]) -> None:
    """Refuse export unless every live RL-delta tensor equals the bound checkpoint."""
    if not live or set(live) != set(checkpoint):
        difference = sorted(set(live).symmetric_difference(checkpoint))[:8]
        raise RuntimeError(f'live/checkpoint current_delta keys differ: {difference}')
    for name in sorted(live):
        left = live[name].detach().cpu()
        right = checkpoint[name]
        if not isinstance(right, Tensor):
            raise TypeError(f'checkpoint current_delta is not a tensor: {name}')
        right = right.detach().cpu()
        if left.shape != right.shape or left.dtype != right.dtype:
            raise RuntimeError(f'live/checkpoint current_delta metadata differs: {name}')
        if not torch.equal(left, right):
            raise RuntimeError(f'live/checkpoint current_delta tensor differs: {name}')

def validate_export_checkpoint_delta(adapter: Any, checkpoint_path: Path, *, policy_state: str='ema') -> Mapping[str, Tensor]:
    if policy_state not in {'current', 'ema'}:
        raise ValueError('export policy_state must be current or ema')
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = payload.get('state') if isinstance(payload, dict) else None
    current_delta = state.get('current_delta') if isinstance(state, dict) else None
    ema_delta = state.get('ema_delta') if isinstance(state, dict) else None
    if not isinstance(current_delta, dict) or not isinstance(ema_delta, dict):
        raise TypeError('RL checkpoint lacks current_delta/ema_delta tensor mappings')
    assert_live_delta_matches_checkpoint(adapter.current_state(), current_delta)
    assert_live_delta_matches_checkpoint(adapter.ema_state_dict(), ema_delta)
    return current_delta if policy_state == 'current' else ema_delta

def fuse_checkpoint_ema_lora_states(*, adapter: Any, checkpoint_ema: Mapping[str, Tensor], state_getter: Any, specialist_scale: float=1.0, rl_scale: float=1.0, fused_scale: float=1.0, policy_state: str='ema') -> dict[str, Tensor]:
    """Select a checkpoint policy state, extract both adapters, then restore current."""
    if policy_state not in {'current', 'ema'}:
        raise ValueError('fusion policy_state must be current or ema')
    with adapter.model_state(policy_state):
        assert_live_delta_matches_checkpoint(adapter.current_state(), checkpoint_ema)
        raw = adapter._raw()
        base = adapter._base(raw)
        specialist = state_getter(base, adapter_name='default')
        rl_delta = state_getter(base, adapter_name='rl_delta')
        return fuse_lora_states(specialist, rl_delta, specialist_scale=specialist_scale, rl_scale=rl_scale, fused_scale=fused_scale)

def _exported_config(teacher: TeacherConfig, output: Path, write_root: Path, *, rank: int | None=None, alpha: int | None=None) -> tuple[Path, TeacherConfig]:
    raw = deepcopy(dict(teacher.raw))
    raw['output_dir'] = str(output)
    raw['lora'] = deepcopy(dict(raw['lora']))
    raw['lora']['rank'] = rank or teacher.lora_rank * 2
    raw['lora']['alpha'] = alpha or teacher.lora_alpha * 2
    path = write_root / 'POST_RL_TEACHER.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
    return (path, load_teacher_config(path))

def export_post_rl_teacher_bundle(*, adapter: Any, rl_config: Any, rl_checkpoint: Path, output: Path) -> Path:
    """Export the algorithm-prescribed checkpoint state as a hash-bound teacher bundle."""
    from peft.utils import get_peft_model_state_dict
    if not True:
        raise ValueError(f'post-RL bundle must use persistent storage: {output}')
    if output.exists():
        raise FileExistsError(f'refusing to overwrite post-RL teacher bundle: {output}')
    policy_state = 'current' if rl_config.algorithm == 'refl' else 'ema'
    export_format = rl_export_format(rl_config.algorithm)
    checkpoint_policy = validate_export_checkpoint_delta(adapter, rl_checkpoint, policy_state=policy_state)
    partial = output.with_name(output.name + '.partial')
    if partial.exists():
        raise FileExistsError(f'stale partial post-RL bundle requires inspection: {partial}')
    teacher = adapter.teacher_config
    source_rank = int(getattr(adapter, 'source_lora_rank', teacher.lora_rank))
    source_alpha = int(getattr(adapter, 'source_lora_alpha', teacher.lora_alpha))
    policy_rank = int(getattr(adapter, 'policy_lora_rank', teacher.lora_rank))
    policy_alpha = int(getattr(adapter, 'policy_lora_alpha', teacher.lora_alpha))
    fused_rank = source_rank + policy_rank
    fused_alpha = fused_rank
    fused = fuse_checkpoint_ema_lora_states(adapter=adapter, checkpoint_ema=checkpoint_policy, state_getter=get_peft_model_state_dict, specialist_scale=source_alpha / source_rank, rl_scale=policy_alpha / policy_rank, fused_scale=fused_alpha / fused_rank, policy_state=policy_state)
    if teacher.lora_dropout != 0:
        raise ValueError('exact post-RL LoRA fusion requires zero inference dropout')
    partial.mkdir(parents=True)
    (_, exported_config) = _exported_config(teacher, output, partial, rank=fused_rank, alpha=fused_alpha)
    if teacher.backbone == 'sd35':
        from diffusers import StableDiffusion3Pipeline
        StableDiffusion3Pipeline.save_lora_weights(partial, transformer_lora_layers=fused, safe_serialization=True)
    else:
        from diffusers import ZImagePipeline
        ZImagePipeline.save_lora_weights(partial, transformer_lora_layers=fused, safe_serialization=True)
    lora = partial / 'pytorch_lora_weights.safetensors'
    if not lora.is_file():
        raise FileNotFoundError(lora)
    reference = Path(rl_config.reference_checkpoint)
    reference_card_path = reference / 'TEACHER_CARD.json'
    reference_card = json.loads(reference_card_path.read_text(encoding='utf-8'))
    artifacts = {'lora_sha256': _sha256(lora)}
    edit = reference / 'EDIT_ADAPTER.safetensors'
    if exported_config.input_mode != 't2i' and edit.is_file():
        exported_edit = partial / edit.name
        shutil.copyfile(edit, exported_edit)
        artifacts['edit_adapter_sha256'] = _sha256(exported_edit)
    card = {**reference_card, 'format': 'rethinkopd-post-rl-teacher-lora-v1', 'route': exported_config.route, 'input_mode': exported_config.input_mode, 'backbone': exported_config.backbone, 'base_model': exported_config.pretrained_model, 'base_model_revision': exported_config.pretrained_revision, 'config_sha256': exported_config.sha256, 'artifacts': artifacts, 'judge_rl': {'format': export_format, 'algorithm': rl_config.algorithm, 'rl_config_sha256': rl_config.sha256, 'rl_checkpoint': str(rl_checkpoint), 'rl_checkpoint_sha256': _sha256(rl_checkpoint), 'reference_checkpoint': str(reference), 'reference_teacher_card_sha256': _sha256(reference_card_path), 'fusion': f'exact concatenation of specialist and checkpoint {policy_state} RL-delta LoRA', 'export_policy_state': f'checkpoint_{policy_state}', 'source_rank': source_rank, 'rl_delta_rank': policy_rank, 'exported_rank': exported_config.lora_rank, 'source_alpha': source_alpha, 'rl_delta_alpha': policy_alpha, 'exported_alpha': exported_config.lora_alpha}}
    (partial / 'TEACHER_CARD.json').write_text(json.dumps(card, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    partial.replace(output)
    return output
