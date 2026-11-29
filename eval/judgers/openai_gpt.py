"""Pinned GPT-5.5 vision judge using the OpenAI Responses API."""
from __future__ import annotations
import base64
import json
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from eval.judgers.base import JudgeRequest

def _data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or 'image/png'
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"

def _judge_prompt(request: JudgeRequest) -> str:
    metadata = request.metadata or {}
    criteria = json.dumps(list(request.criteria), ensure_ascii=False)
    score_template = json.dumps({criterion: 'number from 0 to 10' for criterion in request.criteria}, ensure_ascii=False)
    return f"You are a strict, calibrated visual-generation judge. Score only visible evidence against the requested prompt. Use 0 for complete failure and 10 for fully correct. Do not infer model identity. Return one JSON object with exactly two top-level keys: scores and rationale. The criteria list below is the complete schema, not a theme: scores must contain every listed criterion exactly once and must not add generic dimensions such as Quality, Realism, or Text Rendering unless that exact string is listed. Copy criterion keys verbatim, including spaces, slashes, and capitalization. rationale must be concise and evidence-based.\nRoute: {metadata.get('route', '')}\nSubtask: {metadata.get('subtask', '')}\nPrompt: {request.prompt}\nCriteria JSON: {criteria}\nRequired scores object shape: {score_template}"

def _chat_content(request: JudgeRequest) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{'type': 'text', 'text': _judge_prompt(request)}]
    if request.source_image:
        content.extend([{'type': 'text', 'text': 'SOURCE IMAGE'}, {'type': 'image_url', 'image_url': {'url': _data_uri(request.source_image), 'detail': 'high'}}])
    for (index, image) in enumerate(request.reference_images):
        role = request.reference_roles[index] if index < len(request.reference_roles) else 'reference'
        content.extend([{'type': 'text', 'text': f'REFERENCE {index + 1} ({role})'}, {'type': 'image_url', 'image_url': {'url': _data_uri(image), 'detail': 'high'}}])
    content.extend([{'type': 'text', 'text': 'CANDIDATE OUTPUT'}, {'type': 'image_url', 'image_url': {'url': _data_uri(request.candidate_image), 'detail': 'high'}}])
    return content

def _responses_content(request: JudgeRequest) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{'type': 'input_text', 'text': _judge_prompt(request)}]
    if request.source_image:
        content.extend([{'type': 'input_text', 'text': 'SOURCE IMAGE'}, {'type': 'input_image', 'image_url': _data_uri(request.source_image), 'detail': 'high'}])
    for (index, image) in enumerate(request.reference_images):
        role = request.reference_roles[index] if index < len(request.reference_roles) else 'reference'
        content.extend([{'type': 'input_text', 'text': f'REFERENCE {index + 1} ({role})'}, {'type': 'input_image', 'image_url': _data_uri(image), 'detail': 'high'}])
    content.extend([{'type': 'input_text', 'text': 'CANDIDATE OUTPUT'}, {'type': 'input_image', 'image_url': _data_uri(request.candidate_image), 'detail': 'high'}])
    return content

def _strict_schema(request: JudgeRequest) -> dict[str, Any]:
    properties = {criterion: {'type': 'number', 'minimum': 0, 'maximum': 10} for criterion in request.criteria}
    return {'type': 'json_schema', 'name': 'visual_judge_score', 'strict': True, 'schema': {'type': 'object', 'properties': {'scores': {'type': 'object', 'properties': properties, 'required': list(request.criteria), 'additionalProperties': False}, 'rationale': {'type': 'string'}}, 'required': ['scores', 'rationale'], 'additionalProperties': False}}

def _normalize_result(parsed: dict[str, Any], request: JudgeRequest, raw: dict[str, Any]) -> dict[str, Any]:
    raw_scores = parsed.get('scores')
    if not isinstance(raw_scores, dict) or not set(request.criteria).issubset(raw_scores):
        raise ValueError(f'Judge score keys do not match criteria: {raw_scores}')
    scores = {name: float(raw_scores[name]) for name in request.criteria}
    if any((not 0 <= value <= 10 for value in scores.values())):
        raise ValueError(f'Judge score is outside [0, 10]: {scores}')
    return {'scores': scores, 'overall': sum(scores.values()) / len(scores), 'rationale': str(parsed.get('rationale', '')), 'raw_response': raw, 'usage': raw.get('usage'), 'ignored_score_keys': sorted(set(raw_scores) - set(request.criteria))}

class AzureOpenAIGPTJudge:
    """Vision judge through a configured Azure OpenAI deployment."""
    backend_id = 'azure-openai-gpt-rubric-v1'

    def __init__(self, *, model: str=None, api_key: str | None=None, azure_endpoint: str | None=None, api_version: str | None=None, timeout: float=180.0) -> None:
        if not model:
            raise ValueError('Specify the exact judge model available to your endpoint')
        from openai import AzureOpenAI
        self.model = model
        key = api_key or os.environ.get('AZURE_OPENAI_API_KEY')
        endpoint = azure_endpoint or os.environ.get('AZURE_OPENAI_ENDPOINT')
        version = api_version or os.environ.get('AZURE_OPENAI_API_VERSION', '2024-10-21')
        self._client = AzureOpenAI(azure_endpoint=endpoint, api_version=version, api_key=key, timeout=timeout, max_retries=0)

    def score(self, request: JudgeRequest) -> dict[str, Any]:
        response = self._client.chat.completions.create(model=self.model, messages=[{'role': 'system', 'content': 'Return compact valid JSON only. Never use Markdown fences.'}, {'role': 'user', 'content': _chat_content(request)}], response_format={'type': 'json_object'}, max_completion_tokens=1600)
        message = response.choices[0].message
        if getattr(message, 'refusal', None):
            raise RuntimeError(f'GPT judge refused: {message.refusal}')
        if not message.content:
            raise ValueError('GPT judge returned empty content')
        parsed = json.loads(message.content)
        raw = response.model_dump(mode='json')
        return _normalize_result(parsed, request, raw)

class OpenAIGPTJudge:
    backend_id = 'openai-gpt-rubric-v1'

    def __init__(self, *, model: str=None, api_key: str | None=None, base_url: str='https://api.openai.com/v1', timeout: float=180.0) -> None:
        if not model:
            raise ValueError('Specify the exact judge model available to your endpoint')
        self.model = model
        self._api_key = api_key or os.environ.get('OPENAI_API_KEY')
        if not self._api_key:
            raise ValueError('OPENAI_API_KEY is required for the GPT judge')
        self._url = base_url.rstrip('/') + '/responses'
        self._timeout = timeout

    def score(self, request: JudgeRequest) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{'type': 'input_text', 'text': f"You are a strict visual evaluation judge. Score only visible evidence. Use 0 (complete failure) to 10 (fully correct). Do not compare model identity.\nInstruction: {request.prompt}\nCriteria: {', '.join(request.criteria)}"}]
        if request.source_image:
            content.extend([{'type': 'input_text', 'text': 'SOURCE IMAGE'}, {'type': 'input_image', 'image_url': _data_uri(request.source_image), 'detail': 'high'}])
        for (index, image) in enumerate(request.reference_images):
            role = request.reference_roles[index] if index < len(request.reference_roles) else 'reference'
            content.extend([{'type': 'input_text', 'text': f'REFERENCE {index + 1} ({role})'}, {'type': 'input_image', 'image_url': _data_uri(image), 'detail': 'high'}])
        content.extend([{'type': 'input_text', 'text': 'CANDIDATE OUTPUT'}, {'type': 'input_image', 'image_url': _data_uri(request.candidate_image), 'detail': 'high'}])
        properties = {criterion: {'type': 'number', 'minimum': 0, 'maximum': 10} for criterion in request.criteria}
        payload = {'model': self.model, 'input': [{'role': 'system', 'content': [{'type': 'input_text', 'text': 'Return calibrated criterion scores and a concise evidence-based rationale.'}]}, {'role': 'user', 'content': content}], 'text': {'format': {'type': 'json_schema', 'name': 'visual_judge_score', 'strict': True, 'schema': {'type': 'object', 'properties': {'scores': {'type': 'object', 'properties': properties, 'required': list(request.criteria), 'additionalProperties': False}, 'rationale': {'type': 'string'}}, 'required': ['scores', 'rationale'], 'additionalProperties': False}}}}
        http_request = urllib.request.Request(self._url, data=json.dumps(payload).encode('utf-8'), headers={'Authorization': f'Bearer {self._api_key}', 'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(http_request, timeout=self._timeout) as response:
                raw = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')
            raise RuntimeError(f'OpenAI judge HTTP {exc.code}: {detail[:1000]}') from exc
        parsed = json.loads(_response_output_text(raw))
        scores = {name: float(parsed['scores'][name]) for name in request.criteria}
        return {'scores': scores, 'overall': sum(scores.values()) / len(scores), 'rationale': str(parsed['rationale']), 'raw_response': raw}

def _response_output_text(response: dict[str, Any]) -> str:
    if isinstance(response.get('output_text'), str):
        return response['output_text']
    for item in response.get('output', ()):
        for content in item.get('content', ()):
            if content.get('type') == 'output_text' and isinstance(content.get('text'), str):
                return content['text']
    raise ValueError('OpenAI response has no output_text')
