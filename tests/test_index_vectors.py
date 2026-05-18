"""Tests for biorxiv_finder/index_vectors.py (semantic top-K retrieval)."""

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder import index_vectors
from biorxiv_finder.embedding import EMBEDDING_DIM, to_blob

try:
    import numpy  # noqa: F401
    _NUMPY = True
except Exception:
    _NUMPY = False


def _make_db(vectors):
    """vectors: list of (doi, 1-D float vector). Returns a temp db path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE preprints (doi TEXT PRIMARY KEY, embedding BLOB)")
    for doi, vec in vectors:
        conn.execute("INSERT INTO preprints (doi, embedding) VALUES (?, ?)",
                     (doi, to_blob(vec)))
    conn.commit()
    conn.close()
    return path


def test_topk_orders_by_cosine():
    if not _NUMPY:
        print("SKIP -- test_topk_orders_by_cosine (numpy unavailable)")
        return
    import numpy as np

    index_vectors.reset()
    rng = np.random.default_rng(0)
    vs = []
    for i in range(30):
        v = rng.standard_normal(EMBEDDING_DIM).astype("float32")
        v /= np.linalg.norm(v)
        vs.append((f"10.1101/{i:03d}", v))
    db = _make_db(vs)
    try:
        vi = index_vectors.get_vector_index(db)
        assert vi is not None
        assert len(vi) == 30
        # Query == vector #7 -> it must rank first with cosine ~1.0.
        hits = vi.topk(vs[7][1], k=5)
        assert len(hits) == 5
        assert hits[0][0] == "10.1101/007"
        assert hits[0][1] > 0.999
        # Cosines must be in descending order.
        coss = [c for _doi, c in hits]
        assert coss == sorted(coss, reverse=True)
    finally:
        os.unlink(db)
        index_vectors.reset()
    print("OK -- test_topk_orders_by_cosine")


def test_topk_empty_and_bad_input():
    if not _NUMPY:
        print("SKIP -- test_topk_empty_and_bad_input (numpy unavailable)")
        return
    import numpy as np

    index_vectors.reset()
    v = np.zeros(EMBEDDING_DIM, dtype="float32")
    v[0] = 1.0
    db = _make_db([("10.1101/x", v)])
    try:
        vi = index_vectors.get_vector_index(db)
        assert vi is not None and len(vi) == 1
        assert vi.topk(v, k=0) == []          # k=0 -> nothing
        assert vi.topk(None, k=5) == []       # no query vector
        # k larger than the corpus is clamped, not an error.
        assert len(vi.topk(v, k=99)) == 1
    finally:
        os.unlink(db)
        index_vectors.reset()
    print("OK -- test_topk_empty_and_bad_input")


def test_get_vector_index_missing_db():
    index_vectors.reset()
    vi = index_vectors.get_vector_index("/nonexistent/path/to.db")
    assert vi is None
    index_vectors.reset()
    print("OK -- test_get_vector_index_missing_db")


if __name__ == "__main__":
    test_topk_orders_by_cosine()
    test_topk_empty_and_bad_input()
    test_get_vector_index_missing_db()
    print("\nAll index_vectors tests passed.")
