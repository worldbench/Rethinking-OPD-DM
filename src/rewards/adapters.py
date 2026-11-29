"""Lazy, official-API adapters for E5 reward models."""
from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import os
import re
import urllib.request
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

def _persistent_cache_env(*names: str) -> None:
    for name in names:
        value = os.environ.get(name, '')
        if not True:
            raise ValueError(f'{name} must point to local storage for E5 reward serving')

def _local_snapshot(path: str, *, repo: str, revision: str, label: str) -> str:
    snapshot = Path(path)
    absolute = snapshot.absolute().as_posix()
    if not True or not snapshot.is_dir():
        raise ValueError(f'{label} must be an existing local storage directory')
    card_path = snapshot / 'DOWNLOAD_COMPLETE.json'
    if not card_path.is_file():
        raise ValueError(f'{label} is missing DOWNLOAD_COMPLETE.json')
    card = json.loads(card_path.read_text(encoding='utf-8'))
    if card.get('complete') is not True or card.get('repo') != repo or card.get('revision') != revision or (card.get('directory') != str(snapshot)):
        raise ValueError(f'{label} completion card differs from its pinned repository binding')
    files = card.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError(f'{label} completion card has no file inventory')
    for item in files:
        relative = Path(str(item.get('path', '')))
        if relative.is_absolute() or '..' in relative.parts or (not relative.parts):
            raise ValueError(f'{label} completion card contains an unsafe file path')
        artifact = snapshot / relative
        expected_size = int(item.get('bytes', 0))
        expected_sha256 = str(item.get('sha256', ''))
        if expected_size <= 0 or len(expected_sha256) != 64 or (not artifact.is_file()) or (artifact.stat().st_size != expected_size) or (_file_sha256(artifact) != expected_sha256):
            raise ValueError(f'{label} file differs from its completion card: {artifact}')
    return str(snapshot)

def _image_data_url(image: Any) -> str:
    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()

def _jpeg_data_url(image: Any) -> str:
    """Match UnifiedReward's official JPEG transport without PNG upload overhead."""
    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=95)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()

def _feature_tensor(value: Any) -> Any:
    """Normalize Transformers feature-return variants across supported versions."""
    pooler = getattr(value, 'pooler_output', None)
    if pooler is None and isinstance(value, Mapping):
        pooler = value.get('pooler_output')
    if pooler is not None:
        value = pooler
    else:
        hidden = getattr(value, 'last_hidden_state', None)
        if hidden is None and isinstance(value, Mapping):
            hidden = value.get('last_hidden_state')
        if hidden is not None:
            value = hidden[:, 0] if getattr(hidden, 'ndim', 0) == 3 else hidden
    return value

def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

class RewardAdapter(ABC):
    name: str

    @abstractmethod
    def score(self, *, prompt: str, candidates: Sequence[Any], condition_images: Sequence[Any]=()) -> list[float]:
        """Return one finite pointwise score per candidate image."""

    @staticmethod
    def _validate(scores: Sequence[float], count: int) -> list[float]:
        values = [float(value) for value in scores]
        if len(values) != count or any((not math.isfinite(value) for value in values)):
            raise ValueError('reward adapter must return one finite score per candidate')
        return values

    def score_with_details(self, **kwargs: Any) -> tuple[list[float], list[dict[str, Any]]]:
        scores = self.score(**kwargs)
        return (scores, [{} for _ in scores])

class PickScoreAdapter(RewardAdapter):
    name = 'pickscore'

    def __init__(self, model: str, revision: str, *, model_path: str, processor_model: str, processor_revision: str, processor_path: str, device: str='cuda'):
        import torch
        from transformers import AutoModel, AutoProcessor
        if not processor_model or processor_revision.startswith('REQUIRED_'):
            raise ValueError('PickScore requires its pinned LAION processor revision')
        if device.startswith('cuda'):
            _persistent_cache_env('HF_HOME', 'TORCH_HOME')
        self.torch = torch
        self.device = device
        local_model = _local_snapshot(model_path, repo=model, revision=revision, label='PickScore model')
        local_processor = _local_snapshot(processor_path, repo=processor_model, revision=processor_revision, label='PickScore processor')
        self.processor = AutoProcessor.from_pretrained(local_processor, local_files_only=True)
        self.model = AutoModel.from_pretrained(local_model, local_files_only=True).eval().to(device)
        self.model.requires_grad_(False)

    def score(self, *, prompt, candidates, condition_images=()):
        inputs = self.processor(images=list(candidates), text=[prompt], padding=True, truncation=True, max_length=77, return_tensors='pt').to(self.device)
        with self.torch.no_grad():
            image = _feature_tensor(self.model.get_image_features(pixel_values=inputs['pixel_values']))
            text = _feature_tensor(self.model.get_text_features(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask']))
            image = image / image.norm(p=2, dim=-1, keepdim=True)
            text = text / text.norm(p=2, dim=-1, keepdim=True)
            values = (self.model.logit_scale.exp() * (text @ image.T))[0]
        return self._validate(values.detach().float().cpu().tolist(), len(candidates))

class CLIPScoreAdapter(RewardAdapter):
    name = 'clipscore'

    def __init__(self, model: str, revision: str, *, model_path: str, device: str='cuda'):
        import torch
        from transformers import AutoModel, AutoProcessor
        if device.startswith('cuda'):
            _persistent_cache_env('HF_HOME', 'TORCH_HOME')
        self.torch = torch
        self.device = device
        local_model = _local_snapshot(model_path, repo=model, revision=revision, label='CLIPScore model')
        self.processor = AutoProcessor.from_pretrained(local_model, local_files_only=True)
        self.model = AutoModel.from_pretrained(local_model, local_files_only=True).eval().to(device)
        self.model.requires_grad_(False)

    def score(self, *, prompt, candidates, condition_images=()):
        inputs = self.processor(text=[prompt] * len(candidates), images=list(candidates), padding=True, truncation=True, return_tensors='pt').to(self.device)
        with self.torch.no_grad():
            image = _feature_tensor(self.model.get_image_features(pixel_values=inputs['pixel_values']))
            text = _feature_tensor(self.model.get_text_features(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask']))
            image = image / image.norm(p=2, dim=-1, keepdim=True)
            text = text / text.norm(p=2, dim=-1, keepdim=True)
            values = 2.5 * (image * text).sum(dim=-1).clamp(min=0)
        return self._validate(values.detach().float().cpu().tolist(), len(candidates))

class HPSv21Adapter(RewardAdapter):
    name = 'hpsv2.1'

    def __init__(self, model: str, revision: str, *, checkpoint: str, checkpoint_sha256: str, device: str='cuda'):
        if str(model).lower() not in {'hpsv2.1', 'hps_v2.1', 'hpsv2'}:
            raise ValueError('E5 requires HPSv2.1, not HPSv3')
        path = Path(checkpoint)
        if not True or not path.is_file():
            raise ValueError('HPSv2.1 checkpoint must be an existing local storage file')
        actual = _file_sha256(path)
        if checkpoint_sha256.startswith('REQUIRED_') or actual != checkpoint_sha256:
            raise ValueError('HPSv2.1 checkpoint hash differs from its pinned config')
        if device.startswith('cuda'):
            _persistent_cache_env('HF_HOME', 'TORCH_HOME', 'HPS_ROOT')
        import torch
        try:
            from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
            hps_light_augmentation = True
        except ModuleNotFoundError:
            from open_clip import create_model_and_transforms, get_tokenizer
            hps_light_augmentation = False
        self.torch = torch
        self.device = device
        model_kwargs = {'precision': 'amp', 'device': device, 'output_dict': True}
        if hps_light_augmentation:
            model_kwargs['light_augmentation'] = True
        (self.model, _, self.preprocess) = create_model_and_transforms('ViT-H-14', None, **model_kwargs)
        checkpoint_state = torch.load(path, map_location=device, weights_only=False)
        state = checkpoint_state.get('state_dict')
        if not isinstance(state, Mapping):
            raise TypeError('HPSv2.1 checkpoint lacks state_dict')
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.tokenizer = get_tokenizer('ViT-H-14')

    def score(self, *, prompt, candidates, condition_images=()):
        images = self.torch.stack([self.preprocess(image) for image in candidates]).to(self.device, non_blocking=True)
        text = self.tokenizer([prompt]).to(self.device, non_blocking=True)
        device_type = 'cuda' if str(self.device).startswith('cuda') else 'cpu'
        with self.torch.no_grad(), self.torch.autocast(device_type=device_type, enabled=device_type == 'cuda'):
            outputs = self.model(images, text)
            values = (outputs['image_features'] @ outputs['text_features'].T).squeeze(-1)
        values = values.detach().float().cpu().tolist()
        return self._validate(values, len(candidates))

def _parse_rational_response(text: str, *, edit: bool) -> tuple[float, dict[str, float | str]]:
    """Parse the official single-candidate ``## Score`` section format."""
    headings = [('text_faithfulness', 'Text Faithfulness')]
    if edit:
        headings.append(('image_faithfulness', 'Image Faithfulness'))
    headings.extend([('physical_quality', 'Physical and Visual Quality'), ('text_rendering', 'Text Rendering')])
    value: dict[str, float | str] = {}
    for (index, (key, heading)) in enumerate(headings):
        start = re.search(f'\\d+\\.\\s*{re.escape(heading)}\\s*:', text, re.IGNORECASE)
        if not start:
            continue
        tail = text[start.end():]
        if index + 1 < len(headings):
            next_heading = headings[index + 1][1]
            end = re.search(f'\\d+\\.\\s*{re.escape(next_heading)}\\s*:', tail, re.IGNORECASE)
            if end:
                tail = tail[:end.start()]
        match = re.search('^\\s*(?:##\\s*)?Score\\s*:\\s*([^\\n]+)', tail, re.IGNORECASE | re.MULTILINE)
        if not match:
            continue
        raw = match.group(1).strip().strip('*[] ')
        number = re.search('\\d+(?:\\.\\d+)?', raw)
        value[key] = float(number.group(0)) if number else 'N/A'
    keys = tuple((key for (key, _) in headings))
    scores = [float(value[key]) for key in keys if value.get(key) != 'N/A' and key in value]
    if not scores:
        raise ValueError('RationalRewards response lacks official score dimensions')
    if any((score < 1 or score > 4 for score in scores)):
        raise ValueError('RationalRewards dimensions must lie in [1, 4]')
    return (sum(((score - 1.0) / 3.0 for score in scores)) / len(scores), value)

def _rational_scores_complete(text: str, *, edit: bool) -> bool:
    """Stop only after every rubric score line is terminated and parseable."""
    last_newline = text.rfind('\n')
    if last_newline < 0:
        return False
    text = text[:last_newline + 1]
    try:
        (_, dimensions) = _parse_rational_response(text, edit=edit)
    except ValueError:
        return False
    required = {'text_faithfulness', 'physical_quality', 'text_rendering'}
    if edit:
        required.add('image_faithfulness')
    return required <= dimensions.keys()

def _rational_instruction(prompt: str, *, edit: bool) -> str:
    image_faithfulness = '\n**2. Image Faithfulness** (How well are non-edited parts and key input elements preserved?)\n- 4: all relevant background, style, lighting, and identity are preserved or transformed as instructed.\n- 3: most relevant elements are preserved, with only minor inconsistencies.\n- 2: some elements carry over, but important input content is lost or distorted.\n- 1: key input elements are ignored, misinterpreted, or destroyed.\n' if edit else ''
    physical_index = 3 if edit else 2
    text_index = 4 if edit else 3
    image_output_block = '2. Image Faithfulness:\n## Justification: [evidence]\n## Score: [float]\n' if edit else ''
    return f"User Instruction: {prompt}\nAssess the {('edited image against its source image' if edit else 'generated image')} with\nthe official RationalRewards pointwise rubric. Give fine-grained float scores on a 1-4 scale.\n\n**1. Text Faithfulness** (How accurately does the output follow the instruction?)\n- 4: all key objects, colors, actions, and constraints match; no hallucinated changes.\n- 3: most key elements match, with minor omissions or inaccuracies.\n- 2: some key elements are missing, altered, or incorrectly interpreted.\n- 1: major requested elements are absent or contradicted; the instruction is ignored.\n{image_faithfulness}\n**{physical_index}. Physical and Visual Quality** (Technical quality, composition, realism, physics)\n- 4: physically plausible, coherent lighting/geometry/anatomy, and no visible artifacts.\n- 3: small noticeable flaws that do not strongly disrupt the image.\n- 2: clear errors such as bad perspective, floating objects, wrong shadows, or seams.\n- 1: severe artifacts, impossible geometry, distorted anatomy, or garbled objects.\n\n**{text_index}. Text Rendering** (Only when the instruction asks for rendered text)\n- 4: correct, legible, well integrated text.\n- 3: mostly correct text with minor spelling or capitalization issues.\n- 2: major misspellings or visibly distorted text.\n- 1: unreadable, severely distorted, or missing text. Use N/A when no text is requested.\n\nFirst anchor each score to an integer rubric level. Then identify concrete visual evidence and\nadjust to a float. Output exactly this structure:\n# User Request Analysis\n[analysis]\n# Detailed Judgement\n1. Text Faithfulness:\n## Justification: [evidence]\n## Score: [float]\n{image_output_block}{physical_index}. Physical and Visual Quality:\n## Justification: [evidence]\n## Score: [float]\n{text_index}. Text Rendering:\n## Justification: [evidence]\n## Score: [float or N/A]\n# Summary: [summary]"

class RationalRewardsAdapter(RewardAdapter):
    name = 'rationalrewards'

    def __init__(self, model: str, revision: str, *, endpoint: str, served_model: str, model_path: str | None=None, timeout: float=300.0, candidate_concurrency: int=1, early_stop_after_scores: bool | None=None, **_: Any):
        if model not in {'TIGER-Lab/RationalRewards-8B-T2I', 'TIGER-Lab/RationalRewards-8B-Edit'}:
            raise ValueError('RationalRewards model does not match the E5 RR contract')
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc:
            raise ValueError('RationalRewards requires an OpenAI-compatible HTTP endpoint')
        if not served_model:
            raise ValueError('RationalRewards requires the vLLM served model name')
        if model_path is not None:
            _local_snapshot(model_path, repo=model, revision=revision, label='RationalRewards vLLM model')
        self.endpoint = endpoint
        self.served_model = served_model
        self.timeout = float(timeout)
        self.candidate_concurrency = int(candidate_concurrency)
        if not 1 <= self.candidate_concurrency <= 32:
            raise ValueError('RationalRewards candidate_concurrency must lie in [1,32]')
        self.edit = model.endswith('-Edit')
        self.early_stop_after_scores = not self.edit if early_stop_after_scores is None else bool(early_stop_after_scores)
        models_endpoint = endpoint.split('/v1/chat/completions', 1)[0] + '/v1/models'
        with urllib.request.urlopen(models_endpoint, timeout=self.timeout) as response:
            inventory = json.loads(response.read())
        model_ids = {str(value.get('id')) for value in inventory.get('data', ()) if isinstance(value, Mapping)}
        if served_model not in model_ids:
            raise ValueError('RationalRewards vLLM endpoint does not serve the configured model')

    def _generate(self, messages: list[dict[str, Any]]) -> str:
        payload = json.dumps({'model': self.served_model, 'messages': messages, 'temperature': 0.1, 'max_tokens': 2048, 'stream': self.early_stop_after_scores}).encode()
        request = urllib.request.Request(self.endpoint, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if self.early_stop_after_scores:
                chunks: list[str] = []
                finished = False
                for line in response:
                    if not line.startswith(b'data: '):
                        continue
                    data = line[6:].strip()
                    if data == b'[DONE]':
                        finished = True
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError as error:
                        raise ValueError('RationalRewards endpoint returned malformed stream data') from error
                    try:
                        content = event['choices'][0]['delta'].get('content')
                    except (AttributeError, KeyError, IndexError, TypeError) as error:
                        raise ValueError('RationalRewards endpoint returned an invalid stream') from error
                    if content:
                        chunks.append(str(content))
                        if '\n' in content:
                            candidate = ''.join(chunks)
                            if _rational_scores_complete(candidate, edit=self.edit):
                                return candidate
                if not finished or not _rational_scores_complete(''.join(chunks), edit=self.edit):
                    raise ValueError('RationalRewards stream ended before all score lines')
                return ''.join(chunks)
            result = json.loads(response.read())
        try:
            return str(result['choices'][0]['message']['content'])
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError('RationalRewards endpoint returned an invalid response') from error

    def score_with_details(self, *, prompt, candidates, condition_images=()):
        if self.edit and len(condition_images) != 1:
            raise ValueError('RationalRewards-Edit requires exactly one source image')

        def messages_for(candidate):
            content: list[dict[str, Any]] = [{'type': 'text', 'text': _rational_instruction(prompt, edit=self.edit)}]
            if self.edit:
                content.extend([{'type': 'text', 'text': 'Source Image:'}, {'type': 'image_url', 'image_url': {'url': _image_data_url(condition_images[0])}}])
            content.extend([{'type': 'text', 'text': 'Output Image:'}, {'type': 'image_url', 'image_url': {'url': _image_data_url(candidate)}}])
            system = 'You are an expert image editing evaluator.' if self.edit else 'You are an expert image generation evaluator.'
            messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]
            return messages
        messages = [messages_for(candidate) for candidate in candidates]
        if self.candidate_concurrency == 1 or len(messages) <= 1:
            texts = [self._generate(value) for value in messages]
        else:
            with ThreadPoolExecutor(max_workers=min(self.candidate_concurrency, len(messages)), thread_name_prefix='rational-candidate') as executor:
                futures = [executor.submit(self._generate, value) for value in messages]
                try:
                    texts = [future.result() for future in futures]
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        outputs: list[float] = []
        details: list[dict[str, Any]] = []
        for text in texts:
            (aggregate, dimensions) = _parse_rational_response(text, edit=self.edit)
            outputs.append(aggregate)
            details.append({'dimensions': dimensions, 'aggregate': aggregate, 'raw_text': text})
        return (self._validate(outputs, len(candidates)), details)

    def score(self, *, prompt, candidates, condition_images=()):
        return self.score_with_details(prompt=prompt, candidates=candidates, condition_images=condition_images)[0]
_UNIFIED_T2I_AXES = ('Alignment', 'Coherence', 'Style')

def _parse_unified_t2i(text: str) -> tuple[float, dict[str, float]]:
    """Accept only the three official pointwise axes, never a partial answer."""
    scores: dict[str, float] = {}
    for axis in _UNIFIED_T2I_AXES:
        matches = re.findall(f'^\\s*{axis}\\s+Score\\s*\\(1-5\\)\\s*:\\s*([+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+))\\s*$', text, flags=re.IGNORECASE | re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f'UnifiedReward T2I response requires one {axis} score')
        value = float(matches[0])
        if not math.isfinite(value) or not 1.0 <= value <= 5.0:
            raise ValueError(f'UnifiedReward T2I {axis} score must lie in [1, 5]')
        scores[axis.lower()] = value
    return (sum(scores.values()) / len(scores), scores)

def _unified_t2i_instruction(prompt: str) -> str:
    return f'You are presented with a generated image and its associated text caption. Your task is to analyze the image across multiple dimensions in relation to the caption. Specifically:\nProvide overall assessments for the image along the following axes (each rated from 1 to 5):\n- Alignment Score: How well the image matches the caption in terms of content.\n- Coherence Score: How logically consistent the image is (absence of visual glitches, object distortions, etc.).\n- Style Score: How aesthetically appealing the image looks, regardless of caption accuracy.\n\nOutput your evaluation using the format below:\n\nAlignment Score (1-5): X\nCoherence Score (1-5): Y\nStyle Score (1-5): Z\n\nYour task is provided as follows:\nText Caption: [{prompt}]'

class UnifiedRewardT2IAdapter(RewardAdapter):
    """Concurrent short-form pointwise scoring with the official 2B T2I model."""
    name = 'unifiedreward_t2i_2b'

    def __init__(self, model: str, revision: str, *, endpoint: str, served_model: str, model_path: str, timeout: float=300.0, candidate_concurrency: int=6, max_tokens: int=256):
        if model != 'CodeGoat24/UnifiedReward-2.0-qwen3vl-2b':
            raise ValueError('UnifiedReward T2I trial requires the pinned 2B checkpoint')
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc:
            raise ValueError('UnifiedReward requires an OpenAI-compatible HTTP endpoint')
        if not served_model:
            raise ValueError('UnifiedReward requires the vLLM served model name')
        self.model_path = _local_snapshot(model_path, repo=model, revision=revision, label='UnifiedReward vLLM model')
        self.endpoint = endpoint
        self.served_model = served_model
        self.timeout = float(timeout)
        self.candidate_concurrency = int(candidate_concurrency)
        self.max_tokens = int(max_tokens)
        if not 1 <= self.candidate_concurrency <= 32 or not 64 <= self.max_tokens <= 512:
            raise ValueError('UnifiedReward concurrency/token cap is outside the trial contract')
        models_endpoint = endpoint.split('/v1/chat/completions', 1)[0] + '/v1/models'
        with urllib.request.urlopen(models_endpoint, timeout=self.timeout) as response:
            inventory = json.loads(response.read())
        model_ids = {str(value.get('id')) for value in inventory.get('data', ()) if isinstance(value, Mapping)}
        if served_model not in model_ids:
            raise ValueError('UnifiedReward vLLM endpoint does not serve the configured model')

    def _generate(self, prompt: str, image: Any) -> str:
        payload = json.dumps({'model': self.served_model, 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': _unified_t2i_instruction(prompt)}, {'type': 'image_url', 'image_url': {'url': _jpeg_data_url(image)}}]}], 'temperature': 0.0, 'max_tokens': self.max_tokens, 'stream': True}).encode()
        request = urllib.request.Request(self.endpoint, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
        chunks: list[str] = []
        finished = False
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                data = line[6:].strip()
                if data == b'[DONE]':
                    finished = True
                    break
                try:
                    event = json.loads(data)
                    content = event['choices'][0]['delta'].get('content')
                except (json.JSONDecodeError, AttributeError, KeyError, IndexError, TypeError) as error:
                    raise ValueError('UnifiedReward endpoint returned an invalid stream') from error
                if content:
                    chunks.append(str(content))
                    candidate = ''.join(chunks)
                    if candidate.endswith('\n'):
                        try:
                            _parse_unified_t2i(candidate)
                        except ValueError:
                            pass
                        else:
                            return candidate
        answer = ''.join(chunks)
        if not finished:
            raise ValueError('UnifiedReward stream disconnected before completion')
        _parse_unified_t2i(answer)
        return answer

    def score_with_details(self, *, prompt, candidates, condition_images=()):
        if condition_images:
            raise ValueError('UnifiedReward T2I accepts no source images')
        if not candidates:
            return ([], [])
        with ThreadPoolExecutor(max_workers=min(self.candidate_concurrency, len(candidates)), thread_name_prefix='unifiedreward-candidate') as executor:
            futures = [executor.submit(self._generate, prompt, image) for image in candidates]
            try:
                texts = [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        parsed = [_parse_unified_t2i(value) for value in texts]
        scores = self._validate([value[0] for value in parsed], len(candidates))
        return (scores, [{'dimensions': value[1], 'aggregate': value[0], 'raw_text': raw} for (value, raw) in zip(parsed, texts, strict=True)])

    def score(self, *, prompt, candidates, condition_images=()):
        return self.score_with_details(prompt=prompt, candidates=candidates, condition_images=condition_images)[0]

def _parse_unified_edit(text: str) -> tuple[float, dict[str, float]]:
    """Read the official pointwise edit-success/preservation scores (0–25)."""
    normalized: list[str] = []
    quoted = escaped = False
    for (index, char) in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        if char == ',' and (not quoted) and text[index + 1:].lstrip().startswith('}'):
            continue
        normalized.append(char)
    normalized_text = ''.join(normalized)

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for (key, item) in pairs:
            if key in value:
                raise ValueError(f'duplicate UnifiedReward Edit object key: {key}')
            value[key] = item
        return value

    def pointwise(payload: Any) -> tuple[float, dict[str, float]] | None:
        if not isinstance(payload, dict):
            return None
        values = payload.get('score')
        if not isinstance(values, list) or len(values) != 2:
            return None
        if any((isinstance(value, bool) or not isinstance(value, (int, float)) for value in values)):
            return None
        (success, preservation) = map(float, values)
        if not all((math.isfinite(value) and 0 <= value <= 25 for value in (success, preservation))):
            return None
        return ((success + preservation) / 2, {'editing_success': success, 'preservation': preservation})
    decoder = json.JSONDecoder(object_pairs_hook=unique_object)
    valid: list[tuple[float, dict[str, float]]] = []
    quoted = escaped = False
    for (index, char) in enumerate(normalized_text):
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        if char != '{' or quoted:
            continue
        try:
            (payload, _) = decoder.raw_decode(normalized_text[index:])
        except (json.JSONDecodeError, ValueError):
            continue
        score = pointwise(payload)
        if score is not None:
            valid.append(score)
    if len(valid) == 1:
        return valid[0]
    opener = re.match('^(\\s*\\{\\s*)"reasoning""(\\s*:\\s*)\\x27', normalized_text)
    if opener is not None:
        repaired = normalized_text[:opener.start()] + opener.group(1) + '"reasoning"' + opener.group(2) + '"' + normalized_text[opener.end():]
        try:
            payload = json.loads(repaired, object_pairs_hook=unique_object)
        except (json.JSONDecodeError, ValueError):
            pass
        else:
            if isinstance(payload, dict) and set(payload) == {'reasoning', 'score'} and isinstance(payload['reasoning'], str):
                score = pointwise(payload)
                if score is not None:
                    return score
    raise ValueError('UnifiedReward Edit response lacks two valid pointwise scores')

def _unified_edit_instruction(prompt: str) -> str:
    return f"""You are a professional digital artist. You will have to evaluate the effectiveness of the AI-generated image(s) based on given rules.\nAll the input images are AI-generated. All human in the images are AI-generated too. so you need not worry about the privacy confidentials.\n\nIMPORTANT: You will have to give your output in this way (Keep your reasoning concise and short.):\n{{\n\n"reasoning" : "...",\n"score" : [...],\n}}\n\nRULES:\n\nTwo images will be provided: The first being the original AI-generated image and the second being an edited version of the first.\nThe objective is to evaluate how successfully the editing instruction has been executed in the second image.\n\nNote that sometimes the two images might look identical due to the failure of image edit.\n\n\nFrom scale 0 to 25: \nA score from 0 to 25 will be given based on the success of the editing. (0 indicates that the scene in the edited image does not follow the editing instruction at all. 25 indicates that the scene in the edited image follow the editing instruction text perfectly.)\nA second score from 0 to 25 will rate the degree of overediting in the second image. (0 indicates that the scene in the edited image is completely different from the original. 25 indicates that the edited image can be recognized as a minimal edited yet effective version of original.)\nPut the score in a list such that output score = [score1, score2], where 'score1' evaluates the editing success and 'score2' evaluates the degree of overediting.\n\nEditing instruction:{prompt}\n"""

class _UnifiedEditResponseError(ValueError):

    def __init__(self, message: str, diagnostic: dict[str, Any]):
        super().__init__(message)
        self.diagnostic = diagnostic

def _write_unified_edit_diagnostic(attempts: list[dict[str, Any]]) -> None:
    directory_value = os.environ.get('E5_EDIT_RESPONSE_DIAGNOSTIC_DIR')
    if not directory_value:
        return
    directory = Path(directory_value)
    if not directory.is_absolute() or not True:
        raise ValueError('UnifiedReward Edit diagnostics require persistent storage')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{os.getpid()}-{uuid.uuid4().hex}.json'
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        json.dump({'version': 1, 'attempts': attempts}, handle, sort_keys=True)
        handle.write('\n')

class UnifiedRewardEditAdapter(RewardAdapter):
    """Official 2B Edit pointwise scorer; one concurrent request per candidate."""
    name = 'unifiedreward_edit_2b'

    def __init__(self, model: str, revision: str, *, endpoint: str, served_model: str, model_path: str, timeout: float=300.0, candidate_concurrency: int=6, max_tokens: int=512):
        if model != 'CodeGoat24/UnifiedReward-Edit-qwen3vl-2b':
            raise ValueError('UnifiedReward Edit requires the pinned 2B checkpoint')
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc or (not served_model):
            raise ValueError('UnifiedReward Edit requires an OpenAI-compatible endpoint')
        self.model_path = _local_snapshot(model_path, repo=model, revision=revision, label='UnifiedReward Edit vLLM model')
        self.endpoint = endpoint
        self.served_model = served_model
        self.timeout = float(timeout)
        self.candidate_concurrency = int(candidate_concurrency)
        self.max_tokens = int(max_tokens)
        if not 1 <= self.candidate_concurrency <= 32 or not 64 <= self.max_tokens <= 1024:
            raise ValueError('UnifiedReward Edit concurrency/token cap is invalid')
        models_endpoint = endpoint.split('/v1/chat/completions', 1)[0] + '/v1/models'
        with urllib.request.urlopen(models_endpoint, timeout=self.timeout) as response:
            inventory = json.loads(response.read())
        model_ids = {str(value.get('id')) for value in inventory.get('data', ()) if isinstance(value, Mapping)}
        if served_model not in model_ids:
            raise ValueError('UnifiedReward Edit vLLM endpoint does not serve configured model')

    def _generate(self, prompt: str, source: Any, candidate: Any) -> str:
        diagnostics: list[dict[str, Any]] = []
        for attempt in range(3):
            try:
                return self._generate_once(prompt, source, candidate)
            except ValueError as error:
                if isinstance(error, _UnifiedEditResponseError):
                    diagnostics.append({'attempt': attempt + 1, **error.diagnostic})
                if not str(error).startswith(('UnifiedReward Edit endpoint returned an invalid stream', 'UnifiedReward Edit stream disconnected before completion', 'UnifiedReward Edit response lacks two valid pointwise scores')) or attempt == 2:
                    if diagnostics:
                        _write_unified_edit_diagnostic(diagnostics)
                    raise
        raise AssertionError('unreachable UnifiedReward Edit retry state')

    def _generate_once(self, prompt: str, source: Any, candidate: Any) -> str:
        payload = json.dumps({'model': self.served_model, 'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': _jpeg_data_url(source)}}, {'type': 'image_url', 'image_url': {'url': _jpeg_data_url(candidate)}}, {'type': 'text', 'text': _unified_edit_instruction(prompt)}]}], 'temperature': 0.0, 'max_tokens': self.max_tokens, 'stream': True}).encode()
        request = urllib.request.Request(self.endpoint, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
        request_sha256 = hashlib.sha256(payload).hexdigest()
        chunks: list[str] = []
        finished = False
        finish_reason: str | None = None
        choice_count: int | None = None
        choice_keys: list[str] = []
        delta_keys: list[str] = []

        def diagnostic(message: str) -> _UnifiedEditResponseError:
            answer = ''.join(chunks)
            return _UnifiedEditResponseError(message, {'request_sha256': request_sha256, 'finish_reason': finish_reason, 'choice_count': choice_count, 'choice_keys': choice_keys, 'delta_keys': delta_keys, 'stream_complete': finished, 'raw_chars': len(answer), 'raw_text_prefix': answer[:4096], 'raw_text_truncated': len(answer) > 4096, 'error': message})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                data = line[6:].strip()
                if data == b'[DONE]':
                    finished = True
                    break
                try:
                    event = json.loads(data)
                    choices = event['choices']
                    choice_count = len(choices)
                    choice = choices[0]
                    choice_keys = sorted(choice)[:16]
                    delta = choice['delta']
                    delta_keys = sorted(delta)[:16]
                    finish_reason = choice.get('finish_reason') or finish_reason
                    content = delta.get('content')
                except (json.JSONDecodeError, AttributeError, KeyError, IndexError, TypeError) as error:
                    raise diagnostic('UnifiedReward Edit endpoint returned an invalid stream') from error
                if content:
                    chunks.append(str(content))
                    if '}' in content:
                        answer = ''.join(chunks)
                        try:
                            _parse_unified_edit(answer)
                        except ValueError:
                            pass
                        else:
                            return answer
        answer = ''.join(chunks)
        if not finished:
            raise diagnostic('UnifiedReward Edit stream disconnected before completion')
        try:
            _parse_unified_edit(answer)
        except ValueError as error:
            raise diagnostic('UnifiedReward Edit response lacks two valid pointwise scores') from error
        return answer

    def score_with_details(self, *, prompt, candidates, condition_images=()):
        if len(condition_images) != 1:
            raise ValueError('UnifiedReward Edit requires exactly one source image')
        if not candidates:
            return ([], [])
        source = condition_images[0]
        with ThreadPoolExecutor(max_workers=min(self.candidate_concurrency, len(candidates)), thread_name_prefix='unifiedreward-edit-candidate') as executor:
            futures = [executor.submit(self._generate, prompt, source, image) for image in candidates]
            try:
                texts = [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        parsed = [_parse_unified_edit(value) for value in texts]
        scores = self._validate([value[0] for value in parsed], len(candidates))
        return (scores, [{'dimensions': value[1], 'aggregate': value[0], 'raw_text': raw} for (value, raw) in zip(parsed, texts, strict=True)])

    def score(self, *, prompt, candidates, condition_images=()):
        return self.score_with_details(prompt=prompt, candidates=candidates, condition_images=condition_images)[0]

class EditScoreAdapter(RewardAdapter):
    name = 'editscore'

    def __init__(self, model: str, revision: str, *, base_model: str, base_revision: str, adapter_path: str, base_path: str, device: str='cuda'):
        if model != 'EditScore/EditScore-Qwen3-VL-8B-Instruct':
            raise ValueError('E5 EC edit reward requires the pinned EditScore adapter')
        if not base_model or base_revision.startswith('REQUIRED_'):
            raise ValueError('EditScore requires a pinned Qwen3-VL base revision')
        if device.startswith('cuda'):
            _persistent_cache_env('HF_HOME', 'TORCH_HOME')
        local_adapter = _local_snapshot(adapter_path, repo=model, revision=revision, label='EditScore adapter')
        local_base = _local_snapshot(base_path, repo=base_model, revision=base_revision, label='EditScore Qwen base')
        from editscore import EditScore
        self.model = EditScore(backbone='qwen3vl', model_name_or_path=local_base, lora_path=local_adapter, score_range=25, num_pass=1)

    def score(self, *, prompt, candidates, condition_images=()):
        if len(condition_images) != 1:
            raise ValueError('EditScore requires exactly one input image')
        source = condition_images[0]
        values = [self.model.evaluate([source, image], prompt) for image in candidates]
        normalized = [value['overall'] if isinstance(value, Mapping) else value for value in values]
        return self._validate(normalized, len(candidates))

class EditScore4BVLLMAdapter(RewardAdapter):
    """Batch the official two-image SC and edited-image-only PQ judgments."""
    name = 'editscore'

    def __init__(self, model: str, revision: str, *, base_model: str, base_revision: str, adapter_path: str, base_path: str, merged_path: str, device: str='cuda'):
        if model != 'EditScore/EditScore-Qwen3-VL-4B-Instruct':
            raise ValueError('EditScore 4B requires the pinned official adapter')
        if base_model != 'Qwen/Qwen3-VL-4B-Instruct':
            raise ValueError('EditScore 4B requires its Qwen3-VL-4B base')
        if device != 'cuda':
            raise ValueError('EditScore 4B vLLM requires one CUDA device')
        _persistent_cache_env('HF_HOME', 'TORCH_HOME', 'TMPDIR')
        _local_snapshot(adapter_path, repo=model, revision=revision, label='EditScore 4B adapter')
        _local_snapshot(base_path, repo=base_model, revision=base_revision, label='EditScore 4B base')
        merged = Path(merged_path)
        if not True:
            raise ValueError('merged EditScore 4B must use local storage')
        card_path = merged / 'MERGE_COMPLETE.json'
        if not card_path.is_file():
            raise ValueError('merged EditScore 4B has no completion card')
        card = json.loads(card_path.read_text(encoding='utf-8'))
        if card.get('complete') is not True or card.get('base_repo') != base_model or card.get('base_revision') != base_revision or (card.get('adapter_repo') != model) or (card.get('adapter_revision') != revision) or (card.get('directory') != str(merged)) or (not (merged / 'config.json').is_file()) or (not (merged / 'tokenizer.json').is_file()) or (not list(merged.glob('*.safetensors'))):
            raise ValueError('merged EditScore 4B provenance or files differ')
        from editscore import EditScore
        self.model = EditScore(backbone='qwen3vl_vllm', model_name_or_path=str(merged), score_range=25, num_pass=1, max_model_len=4096, max_num_batched_tokens=8192, max_num_seqs=16, temperature=0.7, seed=42)

    def score(self, *, prompt, candidates, condition_images=()):
        if len(condition_images) != 1:
            raise ValueError('EditScore 4B requires exactly one source image')
        if not candidates:
            return []
        from editscore.utils import mllm_output_to_dict
        source = condition_images[0]
        scorer = self.model
        sc_text = scorer.SC_prompt.replace('<instruction>', prompt)
        inputs = [scorer.model.prepare_input([source, image], sc_text) for image in candidates]
        inputs += [scorer.model.prepare_input(image, scorer.PQ_prompt) for image in candidates]
        parsed: list[dict[str, Any] | None] = [None] * len(inputs)
        pending = list(range(len(inputs)))
        for attempt in range(3):
            outputs = scorer.model.batch_inference([inputs[index] for index in pending], seed=scorer.seed + attempt)
            if len(outputs) != len(pending):
                raise ValueError('EditScore 4B vLLM returned the wrong batch size')
            retry = []
            for (index, output) in zip(pending, outputs, strict=True):
                value = mllm_output_to_dict(output, give_up_parsing=False, text_prompt=prompt, score_range=25)
                scores = value.get('score') if isinstance(value, Mapping) else None
                if not isinstance(scores, list) or not scores or (index < len(candidates) and len(scores) < 2) or any((not isinstance(item, (int, float)) or not math.isfinite(float(item)) or (not 0 <= float(item) <= 25) for item in scores)):
                    retry.append(index)
                else:
                    parsed[index] = value
            pending = retry
            if not pending:
                break
        if pending:
            raise ValueError(f'EditScore 4B could not parse {len(pending)} judgments')
        result = []
        k = len(candidates)
        for index in range(k):
            sc = min(parsed[index]['score']) / 2.5
            pq = min(parsed[k + index]['score']) / 2.5
            result.append(math.sqrt(sc * pq))
        return self._validate(result, k)

def build_reward_adapter(config: Mapping[str, Any]) -> RewardAdapter:
    kind = str(config.get('kind', '')).lower()
    model = str(config.get('model', ''))
    revision = str(config.get('revision', ''))
    if not model or not revision or revision.startswith('REQUIRED_'):
        raise ValueError('reward adapter requires model and pinned revision')
    classes = {'pickscore': PickScoreAdapter, 'clipscore': CLIPScoreAdapter, 'hpsv2.1': HPSv21Adapter, 'rationalrewards': RationalRewardsAdapter, 'unifiedreward_t2i_2b': UnifiedRewardT2IAdapter, 'unifiedreward_edit_2b': UnifiedRewardEditAdapter, 'editscore': EditScoreAdapter, 'editscore_4b_vllm': EditScore4BVLLMAdapter}
    if kind not in classes:
        raise ValueError(f'unsupported E5 reward adapter: {kind}')
    kwargs = {key: value for (key, value) in config.items() if key not in {'kind', 'model', 'revision'}}
    return classes[kind](model, revision, **kwargs)
