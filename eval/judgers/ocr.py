"""Deterministic OCR diagnostics for text-rendering routes.

OCR is diagnostic only; the registered route judge remains Q-Judger/GPT.  The
backend accepts extracted text so the metric is independent of any particular
OCR engine and can be tested without downloading a model.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable


def normalize_ocr_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", text).strip()


def score_text_spans(expected: Iterable[str], extracted: str) -> dict[str, float | int]:
    targets = [normalize_ocr_text(value) for value in expected if normalize_ocr_text(value)]
    observed = normalize_ocr_text(extracted)
    hits = sum(target in observed for target in targets)
    return {
        "exact_span_recall": hits / len(targets) if targets else 1.0,
        "matched_spans": hits,
        "expected_spans": len(targets),
    }
