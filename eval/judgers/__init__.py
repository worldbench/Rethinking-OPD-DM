"""Judge backends."""

from eval.judgers.base import JudgeBackend, JudgeRequest
from eval.judgers.mock import MockJudge
from eval.judgers.ocr import normalize_ocr_text, score_text_spans

__all__ = [
    "JudgeBackend",
    "JudgeRequest",
    "MockJudge",
    "normalize_ocr_text",
    "score_text_spans",
]
