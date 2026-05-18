"""Tests for biorxiv_finder/embedding.py.

The SPECTER2 model itself is never downloaded here — we test the pure-numpy
helpers (BLOB serialization, cosine) and exercise Embedder.encode() with a
stubbed tokenizer + model so the encoding plumbing is covered offline.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from biorxiv_finder import embedding as emb


# ---------- BLOB round-trip ----------

def test_blob_round_trip():
    vec = np.random.RandomState(0).randn(emb.EMBEDDING_DIM).astype(np.float32)
    blob = emb.to_blob(vec)
    assert isinstance(blob, bytes)
    assert len(blob) == emb.EMBEDDING_DIM * 4  # float32
    restored = emb.from_blob(blob)
    assert restored is not None
    assert np.allclose(restored, vec)
    print("OK -- test_blob_round_trip")


def test_to_blob_rejects_wrong_dim():
    try:
        emb.to_blob(np.zeros(10, dtype=np.float32))
    except ValueError:
        print("OK -- test_to_blob_rejects_wrong_dim")
        return
    raise AssertionError("expected ValueError for wrong-dim vector")


def test_from_blob_handles_none_and_garbage():
    assert emb.from_blob(None) is None
    assert emb.from_blob(b"") is None
    # Wrong length → None (with a warning), not a crash.
    assert emb.from_blob(b"\x00\x01\x02") is None
    print("OK -- test_from_blob_handles_none_and_garbage")


# ---------- cosine ----------

def test_cosine_identical_is_one():
    v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert abs(emb.cosine(v, v) - 1.0) < 1e-6
    print("OK -- test_cosine_identical_is_one")


def test_cosine_orthogonal_is_zero():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    assert abs(emb.cosine(a, b)) < 1e-6
    print("OK -- test_cosine_orthogonal_is_zero")


def test_cosine_handles_none_and_zero():
    assert emb.cosine(None, np.ones(3)) == 0.0
    assert emb.cosine(np.zeros(3), np.ones(3)) == 0.0
    print("OK -- test_cosine_handles_none_and_zero")


# ---------- is_available / get_embedder ----------

def test_is_available_returns_bool():
    assert isinstance(emb.is_available(), bool)
    print("OK -- test_is_available_returns_bool")


def test_get_embedder_consistent_with_availability():
    e = emb.get_embedder()
    if emb.is_available():
        assert e is not None
        # Singleton: a second call returns the same object.
        assert emb.get_embedder() is e
    else:
        assert e is None
    print("OK -- test_get_embedder_consistent_with_availability")


# ---------- encode() with a stubbed model ----------

def test_encode_with_stub_model_produces_normalized_vectors():
    """Drive Embedder.encode() without downloading SPECTER2.

    We pre-populate the Embedder's tokenizer/model/device so _ensure_loaded()
    is a no-op, then verify encode() returns L2-normalized vectors of the
    right shape.
    """
    try:
        import torch
    except ImportError:
        print("SKIP -- test_encode_with_stub_model (torch not installed)")
        return

    class StubTokenizer:
        sep_token = "[SEP]"

        def __call__(self, batch, **kwargs):
            n = len(batch)
            return {"input_ids": torch.ones((n, 5), dtype=torch.long)}

    class StubOutput:
        def __init__(self, hidden):
            self.last_hidden_state = hidden

    class StubModel:
        def __call__(self, **inputs):
            n = inputs["input_ids"].shape[0]
            # Deterministic but distinct per-row hidden states.
            torch.manual_seed(0)
            return StubOutput(torch.randn(n, 5, emb.EMBEDDING_DIM))

    e = emb.Embedder()
    e._tokenizer = StubTokenizer()
    e._model = StubModel()
    e._device = "cpu"

    vecs = e.encode([("Title A", "Abstract A"), ("Title B", "Abstract B")])
    assert vecs.shape == (2, emb.EMBEDDING_DIM)
    # Every row should be L2-normalized.
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), norms

    one = e.encode_one("Solo title", "Solo abstract")
    assert one.shape == (emb.EMBEDDING_DIM,)
    print("OK -- test_encode_with_stub_model_produces_normalized_vectors")


def test_encode_empty_input():
    e = emb.Embedder()
    vecs = e.encode([])
    assert vecs.shape == (0, emb.EMBEDDING_DIM)
    print("OK -- test_encode_empty_input")


if __name__ == "__main__":
    test_blob_round_trip()
    test_to_blob_rejects_wrong_dim()
    test_from_blob_handles_none_and_garbage()
    test_cosine_identical_is_one()
    test_cosine_orthogonal_is_zero()
    test_cosine_handles_none_and_zero()
    test_is_available_returns_bool()
    test_get_embedder_consistent_with_availability()
    test_encode_with_stub_model_produces_normalized_vectors()
    test_encode_empty_input()
    print("\nAll embedding tests passed.")
