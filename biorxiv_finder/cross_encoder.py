"""Cross-encoder reranker (Plan A) for Step 6 candidate judgement.

The bi-encoder embeds the article and a candidate preprint INDEPENDENTLY and
compares cosines — fast, good for retrieval, but it never lets the two texts
interact. A cross-encoder reads `[CLS] article [SEP] candidate [SEP]`
jointly and outputs P(match); it is markedly more accurate at the pairwise
"is this the same paper" decision.

Used as a reranker: the bi-encoder retrieves the candidate pool (Step 6's
existing `collect_candidates`), then this scores the top-N and Step 6 accepts
the best if its probability clears a calibrated threshold.

OPTIONAL: if `models/cross_encoder/` is absent — or torch/transformers are
missing — `get_cross_encoder()` returns None and Step 6 falls back to the
decide_match rules. Train the model with tools/train_cross_encoder.py.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

_DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "cross_encoder"
)
_MAX_TOKENS = 512
_TEXT_CAP = 2000          # must match tools/build_pair_dataset.py
_ENCODE_BATCH = 32


def pair_text(title: str, abstract: str) -> str:
    """Join title + abstract the same way the training set was built."""
    t = ((title or "").strip() + ". " + (abstract or "").strip()).strip()
    return t[:_TEXT_CAP]


class CrossEncoder:
    """Thread-safe wrapper around a fine-tuned pair-classification model."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._lock = threading.Lock()
        self._tok = None
        self._model = None
        self._device = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import (AutoTokenizer,
                                      AutoModelForSequenceClassification)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tok = AutoTokenizer.from_pretrained(self.model_path)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path)
            model.to(device)
            model.eval()
            self._tok, self._model, self._device = tok, model, device
            logger.info("Loaded cross-encoder (%s) on %s",
                        self.model_path, device)

    def score(self, article_text: str,
              candidate_texts: Sequence[str]) -> List[float]:
        """P(match) for the article paired with each candidate text."""
        import torch

        if not candidate_texts:
            return []
        self._ensure_loaded()
        out: List[float] = []
        with self._lock:  # serialize GPU access across worker threads
            for start in range(0, len(candidate_texts), _ENCODE_BATCH):
                batch = candidate_texts[start:start + _ENCODE_BATCH]
                enc = self._tok([article_text] * len(batch), list(batch),
                                padding=True, truncation=True,
                                max_length=_MAX_TOKENS, return_tensors="pt")
                enc = {k: v.to(self._device) for k, v in enc.items()}
                with torch.no_grad():
                    logits = self._model(**enc).logits
                    probs = torch.softmax(logits, dim=1)[:, 1]
                out.extend(float(p) for p in probs.cpu())
        return out


_CE: Optional[CrossEncoder] = None
_LOADED = False
_LOCK = threading.Lock()


def get_cross_encoder() -> Optional[CrossEncoder]:
    """Return the process-wide CrossEncoder, or None to fall back to rules."""
    global _CE, _LOADED
    if _LOADED:
        return _CE
    with _LOCK:
        if _LOADED:
            return _CE
        _LOADED = True
        path = os.environ.get("BIORXIV_FINDER_CROSS_ENCODER",
                              str(_DEFAULT_PATH))
        if not Path(path).exists():
            logger.info("cross_encoder: no model at %s; rules fallback.", path)
            return None
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception as e:
            logger.warning("cross_encoder: torch/transformers missing (%s); "
                            "rules fallback.", e)
            return None
        _CE = CrossEncoder(path)
        logger.info("cross_encoder: will load from %s", path)
    return _CE


def reset() -> None:
    """Drop the cached cross-encoder — for tests."""
    global _CE, _LOADED
    _CE = None
    _LOADED = False
