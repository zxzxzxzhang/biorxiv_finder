"""SPECTER2 abstract embeddings for semantic preprint <-> publication matching.

This module wraps allenai's SPECTER2 model (a SciBERT-family encoder fine-tuned
to place a scientific paper's title+abstract into a vector space where related
papers are close). It is the semantic-similarity backbone for Step 4 and Step 6
— replacing lexical title overlap as the *deciding* signal when titles diverge
between a preprint and its published version.

Why SPECTER2 (vs lexical / generic sentence embeddings):
  - Trained on scientific papers; tuned for the exact "are these the same
    paper?" judgement we need.
  - Input is `title <SEP> abstract` — abstracts barely change between preprint
    and publication, so cosine similarity of a true pair is typically >0.95.

Model loading — two tiers, picked automatically:
  1. PREFERRED: `allenai/specter2_base` + the `allenai/specter2` *proximity
     adapter*, loaded via the Hugging Face `adapters` library. The proximity
     adapter is calibrated specifically for paper-similarity.
  2. FALLBACK: `allenai/specter2_base` alone via `transformers.AutoModel`,
     used when the `adapters` library is not installed (or is shadowed by an
     unrelated package of the same name). Still a scientific-paper encoder,
     just without the similarity-tuned head.

Design notes:
  - Heavy deps (torch / transformers) are imported lazily. If they are missing,
    `is_available()` returns False and callers fall back to title-only scoring
    — the pipeline never hard-crashes on a missing model.
  - One process-wide singleton model, guarded by a lock: the pipeline runs
    worker threads, and a single GPU model serialized by a lock is both
    correct and fast (GPU inference dwarfs lock contention).
  - Vectors are L2-normalized, so cosine similarity == dot product.

Install: see requirements.txt (torch, transformers, numpy; adapters optional).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------
# Base encoder + the "proximity" adapter (paper-similarity head).
DEFAULT_MODEL = "allenai/specter2_base"
DEFAULT_ADAPTER = "allenai/specter2"

# SPECTER2 / BERT output width. Stored in the index BLOB; do not change
# without re-embedding the whole corpus.
EMBEDDING_DIM = 768

# SPECTER2 was trained with a 512-token limit; longer abstracts are truncated.
_MAX_TOKENS = 512

# Internal mini-batch size for a single encode() call (bounds GPU memory).
_ENCODE_BATCH = 32


# --------------------------------------------------------------------
# Dependency probing
# --------------------------------------------------------------------
_DEPS_CHECKED = False
_DEPS_OK = False


def is_available() -> bool:
    """Return True if the ML stack needed for embeddings is importable.

    Gates on numpy + torch + transformers only. The `adapters` library is
    optional (see module docstring) and is NOT part of this check — partly
    because an unrelated package of the same name can shadow it.

    Does NOT load the model (that is lazy + expensive).
    """
    global _DEPS_CHECKED, _DEPS_OK
    if _DEPS_CHECKED:
        return _DEPS_OK
    _DEPS_CHECKED = True
    try:
        import numpy  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

        _DEPS_OK = True
    except Exception as e:  # ImportError + any transitive load failure
        logger.warning(
            "Embedding deps unavailable (%s); falling back to title-only "
            "scoring. Install requirements.txt to enable SPECTER2 matching.", e,
        )
        _DEPS_OK = False
    return _DEPS_OK


# --------------------------------------------------------------------
# BLOB (de)serialization — used by the SQLite index
# --------------------------------------------------------------------
def to_blob(vec) -> bytes:
    """Serialize a (EMBEDDING_DIM,) float32 vector to raw bytes for SQLite."""
    import numpy as np

    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != EMBEDDING_DIM:
        raise ValueError(
            f"expected {EMBEDDING_DIM}-d vector, got {arr.shape[0]}"
        )
    return arr.tobytes()


def from_blob(blob: Optional[bytes]):
    """Deserialize a SQLite BLOB back to a float32 numpy vector, or None."""
    if not blob:
        return None
    import numpy as np

    try:
        arr = np.frombuffer(blob, dtype=np.float32)
    except (ValueError, TypeError) as e:
        logger.warning("from_blob: undecodable blob (%s)", e)
        return None
    if arr.shape[0] != EMBEDDING_DIM:
        logger.warning("from_blob: unexpected vector length %d", arr.shape[0])
        return None
    return arr


def cosine(a, b) -> float:
    """Cosine similarity of two vectors.

    Inputs are expected to be L2-normalized (everything this module produces
    is), so this is a dot product; we still normalize defensively in case a
    caller passes a raw vector.
    """
    import numpy as np

    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# --------------------------------------------------------------------
# Optional proximity adapter detection
# --------------------------------------------------------------------
def _load_with_adapter(model_name: str, adapter_name: str):
    """Try to load SPECTER2 base + proximity adapter via the HF `adapters` lib.

    Returns the loaded model on success, or None if the real `adapters`
    library is not importable (it may be missing, or shadowed by an unrelated
    local package — we verify `AutoAdapterModel` actually exists).
    """
    try:
        import adapters
    except Exception:
        return None
    AutoAdapterModel = getattr(adapters, "AutoAdapterModel", None)
    if AutoAdapterModel is None:
        # `adapters` resolved to something that is not the HF library.
        logger.warning(
            "An `adapters` package was found but lacks AutoAdapterModel "
            "(likely a name collision); using SPECTER2 base without the "
            "proximity adapter."
        )
        return None
    try:
        model = AutoAdapterModel.from_pretrained(model_name)
        model.load_adapter(
            adapter_name, source="hf", load_as="proximity", set_active=True,
        )
        return model
    except Exception as e:
        logger.warning(
            "Failed to load SPECTER2 proximity adapter (%s); using base "
            "model without it.", e,
        )
        return None


# --------------------------------------------------------------------
# Device selection
# --------------------------------------------------------------------
def _select_device() -> str:
    """Pick the compute device, guarding against an unusable GPU.

    `torch.cuda.is_available()` only confirms that *a* CUDA device exists — not
    that the installed torch wheel actually ships kernels for it. An older GPU
    (e.g. a Tesla V100, compute capability 7.0) paired with a wheel built only
    for sm_75+ passes `is_available()` but then crashes at the first kernel
    launch with "no kernel image is available for execution on the device".

    So we cross-check the device's compute capability against the wheel's
    compiled arch list (`torch.cuda.get_arch_list()`) and fall back to CPU when
    the GPU is too old, rather than letting encode() crash mid-run.
    """
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    try:
        major, minor = torch.cuda.get_device_capability(0)
        arch_list = torch.cuda.get_arch_list()  # e.g. ['sm_75', 'sm_80', ...]
    except Exception as e:
        logger.warning("Could not probe CUDA device (%s); using CPU.", e)
        return "cpu"

    # Extract the numeric sm_XX targets the wheel was built for.
    sm_targets = []
    for a in arch_list:
        if a.startswith("sm_"):
            digits = "".join(c for c in a[3:] if c.isdigit())
            if digits:
                sm_targets.append(int(digits))
    if sm_targets:
        device_sm = major * 10 + minor
        if device_sm < min(sm_targets):
            logger.warning(
                "GPU '%s' has compute capability %d.%d (sm_%d) but the "
                "installed torch only supports %s — falling back to CPU. "
                "Reinstall a torch build with sm_%d support for GPU speed.",
                torch.cuda.get_device_name(0), major, minor, device_sm,
                ",".join(sorted(f"sm_{s}" for s in set(sm_targets))),
                device_sm,
            )
            return "cpu"
    return "cuda"


# --------------------------------------------------------------------
# Embedder singleton
# --------------------------------------------------------------------
class Embedder:
    """Thread-safe wrapper around a loaded SPECTER2 model."""

    def __init__(self, model_name: str = DEFAULT_MODEL,
                 adapter_name: str = DEFAULT_ADAPTER,
                 use_adapter: bool = True):
        self.model_name = model_name
        self.adapter_name = adapter_name
        # A task-fine-tuned checkpoint (Plan B) is a plain specter2_base that
        # has been retrained — it must NOT get the stock proximity adapter.
        self.use_adapter = use_adapter
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device = None
        self._has_adapter = False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoTokenizer, AutoModel

            device = _select_device()
            tok = AutoTokenizer.from_pretrained(self.model_name)

            model = None
            if self.use_adapter:
                model = _load_with_adapter(self.model_name, self.adapter_name)
            has_adapter = model is not None
            if model is None:
                model = AutoModel.from_pretrained(self.model_name)

            model.to(device)
            model.eval()
            self._tokenizer = tok
            self._model = model
            self._device = device
            self._has_adapter = has_adapter
            logger.info(
                "Loaded SPECTER2 (%s) on %s — proximity adapter: %s",
                self.model_name, device, "yes" if has_adapter else "no (base)",
            )

    def encode(self, items: Sequence[Tuple[str, str]]):
        """Encode (title, abstract) pairs into L2-normalized 768-d vectors.

        Returns a (n, EMBEDDING_DIM) float32 numpy array. An item with neither
        title nor abstract still gets a row — callers should skip empty inputs
        upstream if they care.
        """
        import numpy as np

        if not items:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        self._ensure_loaded()

        import torch

        # SPECTER2 input format: title + [SEP] + abstract.
        sep = self._tokenizer.sep_token or " "
        texts = [
            f"{(title or '').strip()}{sep}{(abstract or '').strip()}"
            for title, abstract in items
        ]

        out_chunks: List["np.ndarray"] = []
        with self._lock:  # serialize GPU access across worker threads
            for start in range(0, len(texts), _ENCODE_BATCH):
                batch = texts[start:start + _ENCODE_BATCH]
                inputs = self._tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=_MAX_TOKENS, return_tensors="pt",
                )
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                with torch.no_grad():
                    output = self._model(**inputs)
                # CLS-token embedding == SPECTER2's paper representation.
                cls = output.last_hidden_state[:, 0, :]
                cls = torch.nn.functional.normalize(cls, p=2, dim=1)
                out_chunks.append(cls.cpu().numpy().astype(np.float32))

        return np.vstack(out_chunks)

    def encode_one(self, title: str, abstract: str):
        """Encode a single (title, abstract) pair → (EMBEDDING_DIM,) vector."""
        return self.encode([(title, abstract)])[0]


_EMBEDDERS: dict = {}
_EMBEDDER_LOCK = threading.Lock()


def get_embedder(model_name: Optional[str] = None,
                 use_adapter: Optional[bool] = None) -> Optional[Embedder]:
    """Return an Embedder for `model_name`, or None if deps are missing.

    Cached per (model, use_adapter): the stock SPECTER2 and a Plan-B
    fine-tuned checkpoint can coexist in one process (the ablation needs
    both). `use_adapter` defaults to True only for the stock SPECTER2 base.
    The model itself is loaded lazily on first encode().
    """
    if not is_available():
        return None
    model_name = (model_name
                  or os.environ.get("BIORXIV_FINDER_EMBED_MODEL", DEFAULT_MODEL))
    if use_adapter is None:
        use_adapter = (model_name == DEFAULT_MODEL)
    key = (model_name, use_adapter)
    e = _EMBEDDERS.get(key)
    if e is not None:
        return e
    with _EMBEDDER_LOCK:
        if key not in _EMBEDDERS:
            _EMBEDDERS[key] = Embedder(model_name=model_name,
                                       use_adapter=use_adapter)
        return _EMBEDDERS[key]
