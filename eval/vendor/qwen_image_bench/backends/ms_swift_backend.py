"""
ms-swift PtEngine inference engine.

Mirrors the swift CLI command used to produce this dataset's *_response_* fields:

    swift infer --infer_backend pt --max_batch_size 4 --seed 2026                 --temperature 0 --top_k 1 --top_p 1                 --repetition_penalty 1.05 --max_new_tokens 4096                 --enable_thinking true

Requires ms-swift>=4.0.0.
"""
import json
import os
from pathlib import Path

def _model_type_from_config(model_path):
    """Disambiguate ms-swift registries without changing judge semantics."""
    config_path = Path(model_path) / 'config.json'
    if not config_path.is_file():
        return None
    value = json.loads(config_path.read_text(encoding='utf-8')).get('model_type')
    return str(value) if value else None

class MsSwiftJudge:

    def __init__(self, model_path, max_batch_size=24, max_new_tokens=4096):
        from swift import TransformersEngine, RequestConfig, InferRequest
        engine_kwargs = {}
        if (device_map := os.environ.get('QJUDGER_DEVICE_MAP')):
            engine_kwargs['device_map'] = device_map
        model_type = _model_type_from_config(model_path)
        template_type = os.environ.get('QJUDGER_TEMPLATE_TYPE', model_type)
        self.engine = TransformersEngine(model_path, max_batch_size=max_batch_size, model_type=model_type, template_type=template_type, **engine_kwargs)
        self.request_config = RequestConfig(max_tokens=max_new_tokens, temperature=0, top_k=1, top_p=1.0, repetition_penalty=1.05, seed=2026)
        try:
            self.engine.default_template.template_meta.template_kwargs = {'enable_thinking': True}
        except AttributeError:
            pass

    def generate_batch(self, items):
        """
        Batch inference for multiple items.
        Each item: {"system_prompt": str, "user_text": str, "image": PIL.Image}
        Returns list of generated text strings.
        """
        from swift import TransformersEngine, RequestConfig, InferRequest
        infer_requests = []
        for item in items:
            messages = [{'role': 'system', 'content': item['system_prompt']}, {'role': 'user', 'content': item['user_text']}]
            infer_requests.append(InferRequest(messages=messages, images=[item['image']]))
        resp_list = self.engine.infer(infer_requests, self.request_config)
        return [r.choices[0].message.content for r in resp_list]
