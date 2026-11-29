"""In-memory HTTP service for independent E5 pointwise reward components."""

from __future__ import annotations

import base64
import io
from collections.abc import Mapping
from typing import Any

from src.rewards.adapters import build_reward_adapter


def _decode_data_url(value: str):
    from PIL import Image

    header, encoded = value.split(",", 1)
    if not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("reward images must be base64 image data URLs")
    payload = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(payload)) as source:
        return source.convert("RGB").copy()


def create_reward_app(component_configs: Mapping[str, Mapping[str, Any]]):
    from fastapi import FastAPI, HTTPException

    if not component_configs:
        raise ValueError("reward service requires at least one component")
    adapters = {
        str(name): build_reward_adapter(config) for name, config in component_configs.items()
    }
    bindings = {
        str(name): {
            "kind": str(config["kind"]),
            "model": str(config["model"]),
            "revision": str(config["revision"]),
            "config": dict(config),
        }
        for name, config in component_configs.items()
    }
    app = FastAPI(title="RethinkOPD E5 reward service")

    @app.get("/health")
    def health():
        return {"status": "ok", "components": bindings}

    @app.post("/v1/e5/score")
    def score(request: dict[str, Any]):
        try:
            names = [str(value) for value in request["components"]]
            if (
                not names
                or len(names) != len(set(names))
                or any(name not in adapters for name in names)
            ):
                raise ValueError("request components must be unique loaded adapter names")
            candidates = [_decode_data_url(value) for value in request["candidates"]]
            conditions = [_decode_data_url(value) for value in request.get("condition_images", [])]
            if not candidates:
                raise ValueError("reward request requires candidate images")
            scored = {
                name: adapters[name].score_with_details(
                    prompt=str(request["prompt"]),
                    candidates=candidates,
                    condition_images=conditions,
                )
                for name in names
            }
            return {
                "version": 1,
                "raw_scores": {name: value[0] for name, value in scored.items()},
                "details": {name: value[1] for name, value in scored.items()},
            }
        except (KeyError, TypeError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        finally:
            for image in locals().get("candidates", ()):  # release decoded image buffers
                image.close()
            for image in locals().get("conditions", ()):
                image.close()

    return app
