"""Deterministic no-model judge used only for end-to-end plumbing tests."""

from __future__ import annotations

import hashlib

from eval.judgers.base import JudgeRequest


class MockJudge:
    backend_id = "mock-v1"
    model = "deterministic-mock-not-for-paper"

    def score(self, request: JudgeRequest) -> dict[str, object]:
        scores: dict[str, float] = {}
        for criterion in request.criteria:
            digest = hashlib.sha256(f"{request.request_id}:{criterion}".encode()).digest()
            scores[criterion] = round(4.0 + int.from_bytes(digest[:2], "big") / 65535 * 4.0, 4)
        return {
            "scores": scores,
            "overall": sum(scores.values()) / len(scores),
            "rationale": "Deterministic mock score; invalid for research claims.",
            "raw_response": None,
        }
