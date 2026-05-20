"""In-memory vector index for semantic candidate retrieval (Step 6).

Step 6's author-anchored FTS search misses whenever the author list changes
between a preprint and its published version. This module is the *recall
engine* that fixes that: it loads ALL preprint embeddings from the SQLite
index into one numpy matrix and, for a query article vector, returns the
top-K nearest preprints by cosine similarity over the **entire** corpus —
with no author/title filtering at the candidate-generation stage.

This mirrors PreprintMatch (Roberts et al., PLOS ONE 2023): maximize recall
by retrieving semantic neighbors globally, then let the decision logic
(`scoring.decide_match`) filter for precision. Candidate *generation* and
candidate *judgement* are deliberately separated.

Memory: ~1.3 GB for the bioRxiv/medRxiv corpus (~413k x 768 float32). Loaded
once per process, lazily, behind a lock; the matrix is read-only and shared
across the pipeline's worker threads (numpy matmul releases the GIL).
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from typing import List, Optional, Tuple

from .embedding import EMBEDDING_DIM

logger = logging.getLogger(__name__)

# Default number of nearest neighbours retrieved per article.
DEFAULT_TOPK = 200


def _numpy_available() -> bool:
    """Vector search needs only numpy — not torch/transformers."""
    try:
        import numpy  # noqa: F401
        return True
    except Exception:
        return False


class VectorIndex:
    """All preprint embeddings as one (N, EMBEDDING_DIM) matrix + DOI list."""

    def __init__(self, dois: List[str], matrix):
        self.dois = dois
        self.matrix = matrix  # np.ndarray (N, EMBEDDING_DIM) float32, L2-normalized

    def __len__(self) -> int:
        return len(self.dois)

    def topk(self, vec, k: int = DEFAULT_TOPK) -> List[Tuple[str, float]]:
        """Return [(doi, cosine), ...] for the k nearest preprints, best first.

        `vec` is the article's SPECTER2 vector. Matrix rows are L2-normalized,
        so a dot product is the cosine similarity.
        """
        import numpy as np

        if vec is None or k <= 0 or len(self.dois) == 0:
            return []
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        if v.shape[0] != EMBEDDING_DIM:
            return []
        norm = float(np.linalg.norm(v))
        if norm == 0.0:
            return []
        v = v / norm

        scores = self.matrix @ v                       # (N,) cosine similarities
        k = min(k, scores.shape[0])
        # argpartition pulls the top-k unsorted in O(N); then sort just those k.
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.dois[int(i)], float(scores[int(i)])) for i in idx]


# Column names are interpolated into SQL — restrict to a safe identifier.
_SAFE_COL = re.compile(r"^[a-z_]+$")

# Process-wide singletons, keyed by (db_path, column). The ablation loads
# both the stock `embedding` and the Plan-B `embedding_ft` matrices at once.
_INDEXES: dict = {}
_FAILED: set = set()
_LOCK = threading.Lock()


def get_vector_index(db_path: str,
                     column: str = "embedding") -> Optional[VectorIndex]:
    """Return the VectorIndex for (`db_path`, `column`), loading it once.

    `column` selects the embedding BLOB column — `embedding` (stock SPECTER2)
    or `embedding_ft` (Plan-B fine-tuned). Returns None when numpy is
    unavailable, the column has no embeddings, or loading fails — callers
    then fall back to FTS-only retrieval. The ~1.3 GB load happens on the
    first call per key; later calls return the cached matrix.
    """
    key = (db_path, column)
    if key in _INDEXES:
        return _INDEXES[key]
    if key in _FAILED:
        return None
    with _LOCK:
        if key in _INDEXES:
            return _INDEXES[key]
        if key in _FAILED:
            return None
        if not _SAFE_COL.match(column) or not _numpy_available():
            _FAILED.add(key)
            return None
        try:
            _INDEXES[key] = _load(db_path, column)
        except Exception as e:
            logger.warning("index_vectors: failed to load %s.%s (%s); "
                            "semantic retrieval disabled.", db_path, column, e)
            _FAILED.add(key)
            return None
    return _INDEXES[key]


def _load(db_path: str, column: str) -> VectorIndex:
    """Load every non-null embedding from `column` into one numpy matrix."""
    import numpy as np

    t0 = time.time()
    conn = sqlite3.connect(db_path)
    try:
        n = conn.execute(
            f"SELECT COUNT(*) FROM preprints WHERE {column} IS NOT NULL"
        ).fetchone()[0]
        matrix = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        dois: List[str] = []
        i = 0
        for doi, blob in conn.execute(
            f"SELECT doi, {column} FROM preprints WHERE {column} IS NOT NULL"
        ):
            arr = np.frombuffer(blob, dtype=np.float32)
            if arr.shape[0] != EMBEDDING_DIM:
                continue  # skip a corrupt row rather than abort the whole load
            matrix[i] = arr
            dois.append(doi)
            i += 1
        if i != n:
            matrix = matrix[:i]
    finally:
        conn.close()

    # Defensive L2-normalization: embed_index.py already normalizes, but a
    # stray un-normalized row would silently skew the cosine ranking.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix /= norms

    logger.info("index_vectors: loaded %d embeddings from '%s' (%.0f MB) in "
                "%.1fs", len(dois), column, matrix.nbytes / 1024 / 1024,
                time.time() - t0)
    return VectorIndex(dois, matrix)


def reset() -> None:
    """Drop all cached indexes — for tests only."""
    _INDEXES.clear()
    _FAILED.clear()
