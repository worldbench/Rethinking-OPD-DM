"""Strict configuration contract for conditioned NFT, OPSD, and ReFL."""
from __future__ import annotations
from src.public_paths import expand_environment
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
import yaml
from src.data.schema import TRAINABLE_ROUTES
from src.rl.reward_rubric import DEFAULT_PROTOCOL_SHA256, load_rubric, protocol_sha256, rubric_sha256
from src.rl.vae_execution import VAE_EXECUTION_MODES
RL_ROUTES = TRAINABLE_ROUTES
OFFICIAL_LEARNING_RATE = 0.0003
OFFICIAL_WEIGHT_DECAY = 0.0001
OFFICIAL_TRAIN_TIMESTEPS_PER_SAMPLE = 9
OFFICIAL_OLD_POLICY_DECAY_SCHEDULE = 'type1'
OFFICIAL_CURRENT_POLICY_EMA_SCHEDULE = 'official_warmup_0p9'
OFFICIAL_SAMPLER_STEPS = 10
OFFICIAL_GUIDANCE_SCALE = 1.0
FORMAL_REWARD_PROTOCOL = 'group_raw_holistic_v4'
FORMAL_MAX_UPDATES = 20
FORMAL_CONDITION_POOL_SIZE = 4096
FORMAL_UNSEEN_PROBE_COUNT = 48
FORMAL_PAIRWISE_ORDERS = ('AB', 'BA')
OPSD_SD35_SINGLE_REWARD_PROFILE = 'opsd_sd35_single_reward_transfer_v1'
OPSD_SD35_SINGLE_REWARD_MAX_UPDATES = 100
OPSD_SD35_SINGLE_REWARD_CONDITION_POOL_SIZE = 12288
OPSD_SD35_SINGLE_REWARD_VALIDATION_UPDATES = 2
OPSD_SD35_SINGLE_REWARD_MINIMUM_MONITOR_UPDATES = 20
POINTWISE_REWARD_PROTOCOL = 'pointwise_score_tokens_v1'
T2I_CONDITION_POOL_ADAPTER = 'train_release_prompt_only_v1'
LEGACY_CONDITION_POOL_ADAPTER = 'teacher_training_stream_v1'
POINTWISE_REWARD_SHARDING = 'k6-fixed-three-endpoint-k2-v1'
REFL_IMAGEREWARD_COMMIT = '78f8051059b34fef8e0032ccb40561c23a2ddbbb'
REFL_IMPLEMENTATION_REVISION = 'imagereward-truncated-prefix-logits-vjp-v1'
REFL_IMAGEREWARD_LEGACY_PROFILE = 'imagereward_refl_logits_matched576_v1'
REFL_IMAGEREWARD_MATCHED_PROFILE = 'imagereward_refl_logits_matched576_lora_v2'
REFL_IMAGEREWARD_TUNED_PROFILE = 'imagereward_refl_logits_matched576_lora_tuned_v3'

def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def _persistent(path: Path) -> bool:
    return bool(str(path))

@dataclass(frozen=True)
class RLConfig:
    path: Path
    raw: dict[str, Any]
    sha256: str
    route: str
    backbone: str
    dataset_manifest: Path
    dataset_manifest_sha256: str
    teacher_config: Path
    reference_checkpoint: Path
    reward_endpoint: str
    reward_model: str
    reward_model_revision: str
    reward_prompt_sha256: str
    reward_rubric_path: Path | None
    reward_protocol_sha256: str
    reward_protocol: str
    output_dir: Path
    world_size: int
    candidates_per_condition: int
    conditions_per_update: int
    condition_pool_size: int
    seed: int
    resolution: int
    max_updates: int
    unseen_probe_count: int
    pairwise_orders: tuple[str, ...]
    beta: float
    kl_weight: float
    train_timesteps_per_sample: int
    old_policy_decay_schedule: str
    current_policy_ema_schedule: str
    sampler_steps: int
    sampler_solver: str
    guidance_scale: float
    save_every_updates: int
    learning_rate: float
    weight_decay: float
    gradient_clip: float
    timestep_min: float
    timestep_max: float
    algorithm: str = 'nft'
    reward_readout: str = 'group'
    reward_compute_dtype: str = 'bfloat16'
    reward_sharding: str = 'disabled'
    reward_shard_endpoints: tuple[str, ...] = ()
    vae_execution_mode: str = 'bf16_default'
    policy_lora_rank: int | None = None
    policy_lora_alpha: int | None = None
    policy_lora_init: str = 'teacher_default'
    policy_precision: str = 'bf16_native'
    condition_pool_adapter: str = LEGACY_CONDITION_POOL_ADAPTER

def load_rl_config(path: str | Path) -> RLConfig:
    path = Path(path).expanduser().resolve()
    raw = expand_environment(yaml.safe_load(path.read_text(encoding='utf-8')) or {})
    algorithm = str(raw.get('algorithm', 'nft'))
    reward_readout = str(raw.get('reward_readout', 'group'))
    pointwise = raw.get('reward_protocol') == POINTWISE_REWARD_PROTOCOL
    reward_compute_dtype = str(raw.get('reward_compute_dtype', 'bfloat16'))
    reward_sharding = str(raw.get('reward_sharding', 'disabled'))
    vae_execution_mode = str(raw.get('vae_execution_mode', 'bf16_default'))
    if vae_execution_mode not in VAE_EXECUTION_MODES:
        raise ValueError('unknown VAE execution mode')
    endpoints_raw = raw.get('reward_shard_endpoints', [])
    if not isinstance(endpoints_raw, list) or any((not isinstance(value, str) for value in endpoints_raw)):
        raise TypeError('reward_shard_endpoints must be a list of endpoint strings')
    reward_shard_endpoints = tuple(endpoints_raw)
    policy_lora_raw = raw.get('policy_lora')
    if policy_lora_raw is None:
        policy_lora_rank = None
        policy_lora_alpha = None
        policy_lora_init = 'teacher_default'
    else:
        if not isinstance(policy_lora_raw, dict):
            raise TypeError('policy_lora must be a mapping')
        unknown_policy_lora = set(policy_lora_raw) - {'rank', 'alpha', 'init'}
        if unknown_policy_lora:
            raise ValueError(f'unknown policy_lora settings: {sorted(unknown_policy_lora)}')
        policy_lora_rank = policy_lora_raw.get('rank')
        policy_lora_alpha = policy_lora_raw.get('alpha')
        policy_lora_init = policy_lora_raw.get('init')
        if type(policy_lora_rank) is not int or policy_lora_rank < 1 or type(policy_lora_alpha) is not int or (policy_lora_alpha < 1) or (policy_lora_init not in {'default', 'gaussian'}):
            raise ValueError('policy_lora requires positive integer rank/alpha and init=default|gaussian')
    policy_precision = str(raw.get('policy_precision', 'bf16_native'))
    if policy_precision not in {'bf16_native', 'official_fp16'}:
        raise ValueError('policy_precision must be bf16_native or official_fp16')
    if 'reward_batching' in raw and type(raw['reward_batching']) is not bool:
        raise TypeError('reward_batching must be an explicit boolean')
    if 'reward_prefix_kv_cache' in raw and type(raw['reward_prefix_kv_cache']) is not bool:
        raise TypeError('reward_prefix_kv_cache must be an explicit boolean')
    pipeline_concurrency = raw.get('reward_pipeline_concurrency', 1)
    if type(pipeline_concurrency) is not int or pipeline_concurrency not in (1, 2):
        raise TypeError('reward_pipeline_concurrency must be the integer 1 or 2')
    checkpoint_policy = raw.get('reward_eval_checkpoint_policy')
    if checkpoint_policy is not None and checkpoint_policy not in {'all', 'language_only', 'pending_direct_validation'}:
        raise ValueError('reward_eval_checkpoint_policy must be all, language_only, or pending validation')
    if raw.get('reward_batching') is True and (not pointwise):
        raise ValueError('reward_batching requires the independent pointwise protocol')
    if reward_sharding not in {'disabled', POINTWISE_REWARD_SHARDING}:
        raise ValueError('unknown pointwise reward sharding contract')
    if reward_sharding == POINTWISE_REWARD_SHARDING:
        if len(reward_shard_endpoints) != 3 or len(set(reward_shard_endpoints)) != 3 or any((urlsplit(value).scheme not in {'http', 'https'} or not urlsplit(value).netloc or urlsplit(value).path not in {'', '/'} or urlsplit(value).query or urlsplit(value).fragment for value in reward_shard_endpoints)):
            raise ValueError('K2x3 reward sharding requires three distinct base HTTP endpoints')
        if not pointwise or raw.get('reward_batching') is not True or raw.get('reward_prefix_kv_cache') is not True or (reward_compute_dtype != 'float32') or (pipeline_concurrency != 1):
            raise ValueError('K2x3 reward sharding requires serial batched full-FP32 prefix-KV scoring')
        if str(raw.get('reward_endpoint', '')).rstrip('/') != reward_shard_endpoints[0].rstrip('/'):
            raise ValueError('reward_endpoint must equal shard0 for fixed monitor scoring')
    elif reward_shard_endpoints:
        raise ValueError('reward_shard_endpoints require the K2x3 sharding contract')
    if reward_compute_dtype not in {'bfloat16', 'bfloat16_fp32_head', 'float32', 'float32_tf32'}:
        raise ValueError('policy reward precision must be bfloat16, bfloat16_fp32_head, float32, or float32_tf32')
    if not pointwise and reward_compute_dtype != 'bfloat16':
        raise ValueError('non-default reward precision requires the independent pointwise protocol')
    if raw.get('reward_prefix_kv_cache') is True and reward_compute_dtype != 'float32':
        raise ValueError('reward_prefix_kv_cache requires the full-FP32 pointwise scorer')
    if pipeline_concurrency == 2 and (raw.get('reward_batching') is not True or raw.get('reward_prefix_kv_cache') is not True or reward_compute_dtype != 'float32'):
        raise ValueError('reward_pipeline_concurrency 2 requires batched full-FP32 prefix-KV scoring')
    if algorithm not in {'nft', 'opsd', 'refl'}:
        raise ValueError('RL algorithm must be nft, opsd, or refl')
    if pointwise:
        if reward_readout not in {'json', 'expectation'}:
            raise ValueError('pointwise reward requires json or expectation readout')
        if algorithm in {'opsd', 'refl'} and reward_readout != 'expectation':
            raise ValueError('OPSD/ReFL requires differentiable expectation reward')
    elif algorithm != 'nft' or reward_readout != 'group':
        raise ValueError('legacy group configurations cannot be relabeled as pointwise/OPSD')
    route = str(raw.get('route', '')).upper()
    backbone = str(raw.get('backbone', '')).lower()
    sampler = raw.get('sampler') or {}
    checkpoint = raw.get('checkpoint') or {}
    if route not in RL_ROUTES:
        raise ValueError(f'RL route must be one of {RL_ROUTES}')
    if backbone not in {'sd35', 'zimage'}:
        raise ValueError('RL backbone must be sd35 or zimage')
    if policy_precision == 'official_fp16' and (algorithm not in {'opsd', 'refl'} or backbone != 'sd35'):
        raise ValueError('official_fp16 policy precision is restricted to SD3.5 OPSD/ReFL')
    world_size = int(raw.get('world_size', 0))
    candidates = int(raw.get('candidates_per_condition', 0))
    output_value = Path(str(raw.get('output_dir', ''))).expanduser()
    diagnostic_probe = 'probes' in tuple((part.lower() for part in output_value.parts))
    recipe_profile = raw.get('recipe_profile')
    official_opsd_k24 = pointwise and algorithm == 'opsd' and diagnostic_probe and (world_size == 6) and (candidates == 24)
    if (world_size, candidates) != (6, 6) and (not official_opsd_k24):
        raise ValueError('conditioned NFT requires world_size=K=6; diagnostic official OPSD may use world_size=6 with the public K=24 group split four ways per rank')
    conditions_per_update = int(raw.get('conditions_per_update', 0))
    single_group_probe = raw.get('engineering_probe') == 'single_condition_k6_opsd_v1'
    if checkpoint_policy == 'pending_direct_validation' and (not single_group_probe):
        raise ValueError('pending reward checkpoint policy is only valid for the blocked probe')
    refl_profiles = {REFL_IMAGEREWARD_LEGACY_PROFILE, REFL_IMAGEREWARD_MATCHED_PROFILE, REFL_IMAGEREWARD_TUNED_PROFILE}
    refl_run = algorithm == 'refl' and (diagnostic_probe or recipe_profile in refl_profiles)
    if algorithm == 'refl' and conditions_per_update != 1:
        raise ValueError('matched ReFL requires exactly one prompt group per optimizer step')
    if conditions_per_update != 100 and (not (diagnostic_probe and (12 <= conditions_per_update < 100 or (single_group_probe and conditions_per_update == 1)) or (refl_run and conditions_per_update == 1))):
        raise ValueError('formal DiffusionNFT requires 100 conditions per update; isolated probes may use 12-99')
    condition_pool_size = int(raw.get('condition_pool_size', 0))
    if condition_pool_size < conditions_per_update:
        raise ValueError('condition_pool_size must be explicitly pinned and at least conditions_per_update')
    if int(raw.get('seed', 0)) != 2026:
        raise ValueError('RL seed must be 2026')
    if int(raw.get('resolution', 0)) != 512:
        raise ValueError('conditioned DiffusionNFT is fixed to 512px')
    if str(checkpoint.get('selection', '')) != 'endpoint_only':
        raise ValueError('RL checkpoint selection must be endpoint_only')
    raw_path_values = {'dataset_manifest': str(raw.get('dataset_manifest', '')).strip(), 'teacher_config': str(raw.get('teacher_config', '')).strip(), 'reference_checkpoint': str(raw.get('reference_checkpoint', '')).strip(), 'output_dir': str(raw.get('output_dir', '')).strip()}
    if any((not value for value in raw_path_values.values())):
        raise ValueError('dataset/teacher/reference/output paths are required')
    required_paths = {'dataset_manifest': Path(str(raw.get('dataset_manifest', ''))).expanduser(), 'teacher_config': Path(str(raw.get('teacher_config', ''))).expanduser(), 'reference_checkpoint': Path(str(raw.get('reference_checkpoint', ''))).expanduser(), 'output_dir': Path(str(raw.get('output_dir', ''))).expanduser()}
    for (label, path_value) in required_paths.items():
        if label == 'teacher_config' or (label == 'output_dir' and diagnostic_probe):
            continue
        if not _persistent(path_value):
            raise ValueError(f'{label} must use persistent storage: {path_value}')
    reward_model = str(raw.get('reward_model', ''))
    reward_revision = str(raw.get('reward_model_revision', ''))
    reward_prompt = str(raw.get('reward_prompt_sha256', ''))
    if reward_model != 'OpenGVLab/InternVL3_5-38B' or not reward_revision or (not reward_prompt):
        raise ValueError('reward model/revision/prompt hash must be pinned')
    manifest_hash = str(raw.get('dataset_manifest_sha256', ''))
    if manifest_hash == 'auto':
        from src.data.manifest import file_sha256
        manifest_hash = file_sha256(required_paths['dataset_manifest'])
        raw['dataset_manifest_sha256'] = manifest_hash
    if len(manifest_hash) != 64 or len(reward_prompt) != 64:
        raise ValueError('dataset manifest and reward prompt require SHA-256 hashes')
    if manifest_hash == '0' * 64 or reward_prompt == '0' * 64:
        raise ValueError('placeholder SHA-256 hashes cannot launch RL')
    rubric_value = str(raw.get('reward_rubric_path', '')).strip()
    reward_rubric_path = Path(rubric_value).expanduser().resolve() if rubric_value else None
    reward_rubric_text = load_rubric(reward_rubric_path)
    actual_rubric_sha256 = rubric_sha256(reward_rubric_text)
    if reward_rubric_path is not None and actual_rubric_sha256 != reward_prompt:
        raise ValueError('reward rubric file hash differs from reward_prompt_sha256')
    reward_protocol_sha256 = protocol_sha256(reward_rubric_text) if reward_rubric_path is not None else DEFAULT_PROTOCOL_SHA256
    condition_pool_adapter = str(raw.get('condition_pool_adapter', LEGACY_CONDITION_POOL_ADAPTER))
    if condition_pool_adapter not in {LEGACY_CONDITION_POOL_ADAPTER, T2I_CONDITION_POOL_ADAPTER}:
        raise ValueError('unknown RL condition pool adapter')
    if route.startswith('T2I-'):
        t2i_values = (pointwise, algorithm == 'nft', reward_readout == 'expectation', reward_compute_dtype == 'bfloat16_fp32_head', raw.get('reward_batching') is False, raw.get('reward_prefix_kv_cache') is False, condition_pool_adapter == T2I_CONDITION_POOL_ADAPTER, reward_rubric_path is not None, str(sampler.get('solver', 'flow')).lower() == ('dpm2' if backbone == 'sd35' else 'flow'))
        if not all(t2i_values):
            raise ValueError('formal T2I RL requires route-specific pointwise NFT logits, the prompt-only train-release adapter, BF16-body/FP32-head singleton scoring, and the backbone-native solver')
    elif condition_pool_adapter != LEGACY_CONDITION_POOL_ADAPTER:
        raise ValueError('prompt-only train-release adapter is restricted to T2I RL')
    max_updates = int(raw.get('max_updates', 0))
    save_every = int(checkpoint.get('save_every_updates', 0))
    if max_updates <= 0 or save_every <= 0:
        raise ValueError('max_updates and checkpoint save interval must be positive')
    reward_protocol = str(raw.get('reward_protocol', ''))
    unseen_probe_count = int(raw.get('unseen_probe_count', 0))
    monitor = raw.get('reward_monitor') or {}
    if not isinstance(monitor, dict) or type(monitor.get('enabled', False)) is not bool:
        raise ValueError('reward_monitor must be a mapping with boolean enabled')
    if monitor.get('enabled', False):
        if not pointwise:
            raise ValueError('fixed pointwise reward monitoring requires pointwise protocol')
        for key in ('count', 'every_updates', 'patience'):
            if type(monitor.get(key)) is not int or monitor[key] < 1:
                raise ValueError(f'reward_monitor {key} must be a positive integer')
        minimum_updates = monitor.get('minimum_updates', 1)
        if type(minimum_updates) is not int or not 1 <= minimum_updates <= max_updates:
            raise ValueError('reward_monitor minimum_updates must be an integer in [1,max_updates]')
        delta = monitor.get('min_delta')
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or (not 0 < delta < 4):
            raise ValueError('reward_monitor min_delta must be finite and in (0,4)')
        if condition_pool_size < max_updates * conditions_per_update + unseen_probe_count + monitor['count']:
            raise ValueError('reward_monitor needs disjoint train/final/monitor conditions')
        thresholds = monitor.get('minimum_expected_by_update', [])
        if not isinstance(thresholds, list) or len(thresholds) > max_updates or any((isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(float(value))) or (not 1 <= float(value) <= 5) for value in thresholds)):
            raise ValueError('reward_monitor minimum_expected_by_update must be a bounded list on 1–5')
    if single_group_probe and (not diagnostic_probe or not pointwise or algorithm != 'opsd' or (reward_readout != 'expectation') or (raw.get('reward_batching') is not True) or (raw.get('reward_prefix_kv_cache') is not True) or (pipeline_concurrency != 1) or (reward_compute_dtype != 'float32') or (checkpoint_policy not in {'all', 'language_only'}) or (raw.get('reward_recipe_status') != 'accepted') or (max_updates != 1) or (conditions_per_update != 1) or (save_every != 1) or monitor.get('enabled', False)):
        raise ValueError('single-condition engineering probe requires an accepted full-FP32 batched prefix-KV serial-micro2/checkpoint-policy recipe, one condition/update, one update, checkpoint every update, and no monitor')
    pairwise_orders = tuple((str(value) for value in raw.get('pairwise_orders') or ()))
    if reward_protocol not in {FORMAL_REWARD_PROTOCOL, POINTWISE_REWARD_PROTOCOL}:
        raise ValueError('conditioned DiffusionNFT requires group_raw_holistic_v4 reward')
    if pointwise and pairwise_orders:
        raise ValueError('pointwise main evaluation forbids joint candidate AB/BA requests')
    if recipe_profile not in {None, OPSD_SD35_SINGLE_REWARD_PROFILE, REFL_IMAGEREWARD_LEGACY_PROFILE, REFL_IMAGEREWARD_MATCHED_PROFILE, REFL_IMAGEREWARD_TUNED_PROFILE}:
        raise ValueError('unknown formal RL recipe_profile')
    if not diagnostic_probe:
        if recipe_profile in refl_profiles:
            profile_values = (pointwise, algorithm == 'refl', backbone == 'sd35', reward_readout == 'expectation', max_updates == 96, conditions_per_update == 1, condition_pool_size == FORMAL_CONDITION_POOL_SIZE, unseen_probe_count == FORMAL_UNSEEN_PROBE_COUNT, pairwise_orders == (), save_every == 48, monitor == {'enabled': True, 'count': 24, 'every_updates': 48, 'patience': 3, 'min_delta': 0.01, 'minimum_updates': 96})
            if not all(profile_values):
                raise ValueError('formal matched ReFL requires the exact ImageReward/logits 96-step, K=6, 576-trajectory profile with fixed24 monitoring at steps 48/96')
        elif recipe_profile == OPSD_SD35_SINGLE_REWARD_PROFILE:
            profile_values = (pointwise, algorithm == 'opsd', backbone == 'sd35', reward_readout == 'expectation', max_updates == OPSD_SD35_SINGLE_REWARD_MAX_UPDATES, condition_pool_size == OPSD_SD35_SINGLE_REWARD_CONDITION_POOL_SIZE, unseen_probe_count == FORMAL_UNSEEN_PROBE_COUNT, pairwise_orders == (), save_every == OPSD_SD35_SINGLE_REWARD_VALIDATION_UPDATES, raw.get('staged_validation_updates') == OPSD_SD35_SINGLE_REWARD_VALIDATION_UPDATES, math.isclose(float(raw.get('beta', 0.0)), 1.0, rel_tol=0.0, abs_tol=1e-12), monitor == {'enabled': True, 'count': 12, 'every_updates': 1, 'patience': 3, 'min_delta': 0.01, 'minimum_updates': OPSD_SD35_SINGLE_REWARD_MINIMUM_MONITOR_UPDATES})
            if not all(profile_values):
                raise ValueError('paper-recipe OPSD transfer requires SD3.5 pointwise expectation, beta=1.0, 100 updates, a 12288-condition pool, a 2-update validation checkpoint, no early stop before update 20, and 48 unseen cases')
        else:
            formal_values = (pointwise, algorithm == 'nft', max_updates == FORMAL_MAX_UPDATES, condition_pool_size == 3000, unseen_probe_count == 0, pairwise_orders == (), save_every == 5, not monitor['enabled']) if raw.get('data_release') == 'public_3k_v1' else (max_updates == FORMAL_MAX_UPDATES, condition_pool_size == FORMAL_CONDITION_POOL_SIZE, unseen_probe_count == FORMAL_UNSEEN_PROBE_COUNT, pairwise_orders == (() if pointwise else FORMAL_PAIRWISE_ORDERS), save_every == 5)
            if not all(formal_values):
                raise ValueError('formal specialist RL requires 20 updates, a 4096-condition pool, checkpoints every 5 updates, and 48 unseen AB/BA pairs')
    timestep_min = float(raw.get('timestep_min', 0.02))
    timestep_max = float(raw.get('timestep_max', 0.98))
    if not 0 < timestep_min < timestep_max < 1:
        raise ValueError('timestep bounds must satisfy 0 < min < max < 1')
    sampler_steps = int(sampler.get('steps', 0))
    sampler_solver = str(sampler.get('solver', 'flow')).lower()
    guidance_scale = float(sampler.get('guidance_scale', 0))
    if sampler_steps != OFFICIAL_SAMPLER_STEPS or not math.isclose(guidance_scale, OFFICIAL_GUIDANCE_SCALE, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError('official-parity sampler requires exactly 10 steps and guidance_scale=1')
    if sampler_solver not in {'flow', 'dpm2'}:
        raise ValueError('RL sampler solver must be flow or dpm2')
    beta = float(raw.get('beta', 0.1))
    kl_weight = float(raw.get('kl_weight', 0.0001))
    train_timesteps_per_sample = int(raw.get('train_timesteps_per_sample', 0))
    old_policy_decay_schedule = str(raw.get('old_policy_decay_schedule', ''))
    current_policy_ema_schedule = str(raw.get('current_policy_ema_schedule', ''))
    learning_rate = float(raw.get('learning_rate', 0.0))
    weight_decay = float(raw.get('weight_decay', -1.0))
    gradient_clip = float(raw.get('gradient_clip', 1.0))
    if kl_weight < 0 or gradient_clip < 0 or (algorithm != 'refl' and beta <= 0):
        raise ValueError('RL loss and gradient settings are invalid')
    if algorithm == 'refl' and (beta != 0 or kl_weight != 0):
        raise ValueError('canonical ReFL has no NFT beta or reference KL term')
    expected_training_points = 1 if algorithm in {'opsd', 'refl'} else OFFICIAL_TRAIN_TIMESTEPS_PER_SAMPLE
    if train_timesteps_per_sample != expected_training_points:
        raise ValueError(f'{algorithm} training requires {expected_training_points} timesteps per sample')
    if algorithm == 'refl':
        if raw.get('reward_batching') is not True or raw.get('reward_prefix_kv_cache') is not True or pipeline_concurrency != 1 or (reward_compute_dtype != 'float32') or (checkpoint_policy != 'all') or (raw.get('reward_recipe_status') != 'accepted'):
            raise ValueError('ReFL logits VJP requires the accepted serial batched full-FP32 prefix-KV reward recipe with checkpoint policy all')
        settings = dict(raw.get('refl') or {})
        expected_refl = {'implementation_revision': REFL_IMPLEMENTATION_REVISION, 'reference': 'zai-org/ImageReward', 'reference_commit': REFL_IMAGEREWARD_COMMIT, 'grad_scale': 0.001, 'hinge_margin': 5.0, 'late_fraction': 0.25, 'matched_nft_conditions_per_update': 48, 'matched_nft_updates': 2, 'matched_total_trajectories': 576, 'prefix_policy': 'current', 'prefix_grad': False, 'late_denoiser_forwards_with_grad': 1, 'endpoint_regression': False, 'group_advantage': False}
        if recipe_profile != REFL_IMAGEREWARD_LEGACY_PROFILE:
            expected_refl.update({'reference_entrypoint': 'ReFL_SDXL_LoRA.py', 'optimized_parameters': 'lora', 'deployment_policy_state': 'current'})
        if recipe_profile == REFL_IMAGEREWARD_TUNED_PROFILE:
            expected_refl['learning_rate_schedule'] = {'type': 'two_stage_multiplier', 'boundary_update': 48, 'first_multiplier': 1.5, 'second_multiplier': 0.01}
        actual_trajectories = max_updates * conditions_per_update * candidates
        matched_trajectories = int(settings.get('matched_nft_conditions_per_update', 0)) * int(settings.get('matched_nft_updates', 0)) * candidates
        if backbone != 'sd35' or not pointwise or (not refl_run) or (candidates != world_size) or (conditions_per_update != 1) or (settings != expected_refl) or (actual_trajectories != expected_refl['matched_total_trajectories']) or (matched_trajectories != expected_refl['matched_total_trajectories']):
            raise ValueError(f'matched ReFL requires SD3.5 pointwise K=6, one prompt group per optimizer step, and the pinned ImageReward/logits sample contract {expected_refl}')
    elif algorithm == 'opsd':
        if kl_weight != 0:
            raise ValueError('canonical OPSD detached-target loss does not add NFT reference KL')
        settings = dict(raw.get('opsd') or {})
        advantage_mode = settings.pop('advantage_mode', 'legacy_matched_optimality')
        if advantage_mode not in {'legacy_matched_optimality', 'official_global_std'}:
            raise ValueError('OPSD advantage_mode must be legacy_matched_optimality or official_global_std')
        curvature_mode = settings.pop('curvature_mode', 'dual')
        target_mode = settings.pop('target_mode', 'replace')
        aux_lambda = float(settings.pop('aux_lambda', 0.0))
        nft_aux_lambda = float(settings.pop('nft_aux_lambda', 0.0))
        nft_aux_timesteps = int(settings.pop('nft_aux_timesteps', 0))
        nft_aux_schedule_raw = settings.pop('nft_aux_lambda_schedule', [])
        if not isinstance(nft_aux_schedule_raw, list):
            raise TypeError('OPSD nft_aux_lambda_schedule must be a list')
        nft_aux_schedule = tuple((float(value) for value in nft_aux_schedule_raw))
        if nft_aux_schedule and len(nft_aux_schedule) != max_updates:
            raise ValueError('OPSD NFT auxiliary schedule must contain one weight per update')
        query_schedule_raw = settings.pop('query_loss_lambda_schedule', [])
        if not isinstance(query_schedule_raw, list):
            raise TypeError('OPSD query_loss_lambda_schedule must be a list')
        query_schedule = tuple((float(value) for value in query_schedule_raw))
        if query_schedule and len(query_schedule) != max_updates:
            raise ValueError('OPSD query-loss schedule must contain one weight per update')
        nft_aux_beta = float(settings.pop('nft_aux_beta', beta))
        nft_aux_kl_weight = float(settings.pop('nft_aux_kl_weight', kl_weight))
        nft_aux_beta_schedule_raw = settings.pop('nft_aux_beta_schedule', [])
        if not isinstance(nft_aux_beta_schedule_raw, list):
            raise TypeError('OPSD nft_aux_beta_schedule must be a list')
        nft_aux_beta_schedule = tuple((float(value) for value in nft_aux_beta_schedule_raw))
        nft_aux_kl_schedule_raw = settings.pop('nft_aux_kl_weight_schedule', [])
        if not isinstance(nft_aux_kl_schedule_raw, list):
            raise TypeError('OPSD nft_aux_kl_weight_schedule must be a list')
        nft_aux_kl_schedule = tuple((float(value) for value in nft_aux_kl_schedule_raw))
        optimizer_reset_raw = settings.pop('optimizer_reset_before_updates', [])
        if not isinstance(optimizer_reset_raw, list) or any((type(value) is not int for value in optimizer_reset_raw)):
            raise TypeError('OPSD optimizer_reset_before_updates must be a list of integers')
        optimizer_reset_before_updates = tuple(optimizer_reset_raw)
        for (name, schedule) in (('beta', nft_aux_beta_schedule), ('KL', nft_aux_kl_schedule)):
            if schedule and len(schedule) != max_updates:
                raise ValueError(f'OPSD NFT auxiliary {name} schedule must contain one value per update')
        if nft_aux_beta <= 0 or nft_aux_kl_weight < 0:
            raise ValueError('OPSD NFT auxiliary objective settings are invalid')
        if any((value <= 0 for value in nft_aux_beta_schedule)) or any((value < 0 for value in nft_aux_kl_schedule)):
            raise ValueError('OPSD NFT auxiliary objective schedules are invalid')
        matched_nft_aux_objective = math.isclose(nft_aux_beta, 0.1, rel_tol=0.0, abs_tol=1e-12) and math.isclose(nft_aux_kl_weight, 0.0001, rel_tol=0.0, abs_tol=1e-12)
        legacy_opsd_aux_objective = math.isclose(nft_aux_beta, beta, rel_tol=0.0, abs_tol=1e-12) and math.isclose(nft_aux_kl_weight, kl_weight, rel_tol=0.0, abs_tol=1e-12)
        switched_nft_aux_objective = nft_aux_beta_schedule == (beta, 0.1) and nft_aux_kl_schedule == (kl_weight, 0.0001)
        n_ascent = settings.pop('n_ascent', None)
        eta = settings.pop('eta', None)
        expected_opsd = {'rho': 0.1, 'query_sigma': 0.278 if backbone == 'sd35' else 0.273, 'adv_clip_max': 5.0}
        allowed_inner = {(2, 1.0, 'dual'), (1, 1.0, 'dual'), (1, 0.7, 'dual'), (2, 1.0, 'dominant_branch'), (2, 1.0, 'negative_branch'), (2, 1.0, 'positive_branch'), (2, 1.0, 'reflected_positive')} if diagnostic_probe else {(2, 1.0, 'dual')}
        allowed_targets = {('replace', 0.0), ('aux', 0.25), ('aux', 0.5), ('aux', 1.0)} if diagnostic_probe else {('replace', 0.0)}
        allowed_nft_aux = {(0.0, 0), (0.5, 9), (1.0, 9), (2.0, 9), (3.0, 9), (4.0, 9), (8.0, 9), (16.0, 9)} if diagnostic_probe else {(0.0, 0)}
        allowed_nft_aux_schedules = {(4.0, 1.0), (4.0, 4.0), (4.0, 8.0)} if diagnostic_probe else set()
        nft_aux_valid = (nft_aux_lambda, nft_aux_timesteps) in allowed_nft_aux and (not nft_aux_schedule) and (not query_schedule) and (not nft_aux_beta_schedule) and (not nft_aux_kl_schedule) and (legacy_opsd_aux_objective or matched_nft_aux_objective) or (nft_aux_lambda == 0.0 and nft_aux_timesteps == 9 and matched_nft_aux_objective and (not nft_aux_beta_schedule) and (not nft_aux_kl_schedule) and (nft_aux_schedule == (4.0, 8.0) and (not query_schedule) or (nft_aux_schedule == (4.0, 1.0) and query_schedule == (1.0, 0.0)))) or (nft_aux_lambda == 0.0 and nft_aux_timesteps == 9 and switched_nft_aux_objective and (nft_aux_schedule == (4.0, 4.0) and (not query_schedule) or (nft_aux_schedule == (4.0, 8.0) and (not query_schedule)) or (nft_aux_schedule == (4.0, 1.0) and query_schedule == (1.0, 0.0))))
        optimizer_reset_valid = not optimizer_reset_before_updates or (diagnostic_probe and optimizer_reset_before_updates == (2,) and switched_nft_aux_objective and (nft_aux_schedule == (4.0, 1.0)) and (query_schedule == (1.0, 0.0)))
        if settings != expected_opsd or (n_ascent, eta, curvature_mode) not in allowed_inner or (target_mode, aux_lambda) not in allowed_targets or (not nft_aux_valid) or (not optimizer_reset_valid):
            pinned = dict(expected_opsd, allowed_n_ascent_eta_curvature=sorted(allowed_inner), allowed_target_mode_aux_lambda=sorted(allowed_targets), allowed_nft_aux_lambda_timesteps=sorted(allowed_nft_aux), allowed_nft_aux_lambda_schedules=sorted(allowed_nft_aux_schedules), allowed_query_loss_lambda_schedules=[(1.0, 0.0)], allowed_nft_aux_beta_schedules=[(beta, 0.1)], allowed_nft_aux_kl_weight_schedules=[(kl_weight, 0.0001)], allowed_optimizer_reset_before_updates=[(2,)], allowed_nft_aux_objectives=[{'beta': beta, 'kl_weight': kl_weight}, {'beta': 0.1, 'kl_weight': 0.0001}])
            raise ValueError(f'OPSD settings must explicitly pin {pinned}')
    if old_policy_decay_schedule != OFFICIAL_OLD_POLICY_DECAY_SCHEDULE:
        raise ValueError('official-parity old-policy decay schedule must be type1')
    if current_policy_ema_schedule != OFFICIAL_CURRENT_POLICY_EMA_SCHEDULE:
        raise ValueError('official-parity current-policy EMA schedule must be official_warmup_0p9')
    expected_lr = 1e-05 if recipe_profile == REFL_IMAGEREWARD_LEGACY_PROFILE else 0.0001 if algorithm == 'refl' else OFFICIAL_LEARNING_RATE
    expected_weight_decay = 0.01 if algorithm == 'refl' else OFFICIAL_WEIGHT_DECAY
    if not math.isclose(learning_rate, expected_lr, rel_tol=0.0, abs_tol=1e-12) or not math.isclose(weight_decay, expected_weight_decay, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError('optimizer differs from the selected NFT/OPSD or ImageReward ReFL recipe')
    normalized = json.loads(json.dumps(raw, sort_keys=True))
    return RLConfig(path=path, raw=normalized, sha256=_hash(normalized), route=route, backbone=backbone, dataset_manifest=required_paths['dataset_manifest'], dataset_manifest_sha256=manifest_hash, teacher_config=required_paths['teacher_config'], reference_checkpoint=required_paths['reference_checkpoint'], reward_endpoint=str(raw.get('reward_endpoint', 'http://127.0.0.1:18081')), reward_model=reward_model, reward_model_revision=reward_revision, reward_prompt_sha256=reward_prompt, reward_rubric_path=reward_rubric_path, reward_protocol_sha256=reward_protocol_sha256, reward_protocol=reward_protocol, output_dir=required_paths['output_dir'], world_size=world_size, candidates_per_condition=candidates, conditions_per_update=conditions_per_update, condition_pool_size=condition_pool_size, seed=2026, resolution=512, max_updates=max_updates, unseen_probe_count=unseen_probe_count, pairwise_orders=pairwise_orders, beta=beta, kl_weight=kl_weight, train_timesteps_per_sample=train_timesteps_per_sample, old_policy_decay_schedule=old_policy_decay_schedule, current_policy_ema_schedule=current_policy_ema_schedule, sampler_steps=sampler_steps, sampler_solver=sampler_solver, guidance_scale=guidance_scale, save_every_updates=save_every, learning_rate=learning_rate, weight_decay=weight_decay, gradient_clip=gradient_clip, timestep_min=timestep_min, timestep_max=timestep_max, algorithm=algorithm, reward_readout=reward_readout, reward_compute_dtype=reward_compute_dtype, reward_sharding=reward_sharding, reward_shard_endpoints=reward_shard_endpoints, vae_execution_mode=vae_execution_mode, policy_lora_rank=policy_lora_rank, policy_lora_alpha=policy_lora_alpha, policy_lora_init=policy_lora_init, policy_precision=policy_precision, condition_pool_adapter=condition_pool_adapter)
