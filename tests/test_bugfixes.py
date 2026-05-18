"""Tests for the bugs found in the code review of 2026-05-12.

Each test names the specific bug it's regression-testing.
"""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder import step1_biorxiv_pubs, step4_title_match, step5_pmc_fulltext
from biorxiv_finder.server_detection import guess_server_from_doi
from biorxiv_finder.models import ArticleMeta, Author


# ====================================================================
# BUG 1: guess_server_from_doi didn't recognize 10.64898/ (medRxiv new prefix)
# ====================================================================

def test_bug1_guess_server_handles_medrxiv_new_prefix():
    """medRxiv switched to 10.64898/ prefix post-2025. Make sure we recognize it."""
    # The medRxiv new prefix → always medrxiv
    assert guess_server_from_doi("10.64898/2025.03.15.12345") == "medrxiv"
    assert guess_server_from_doi("10.64898/anything") == "medrxiv"
    print("OK -- test_bug1_guess_server_handles_medrxiv_new_prefix")


def test_bug1_guess_server_still_handles_old_format():
    """Don't regress the existing 10.1101/ heuristic."""
    # bioRxiv: 6-digit suffix
    assert guess_server_from_doi("10.1101/2024.01.15.575889") == "biorxiv"
    # medRxiv: 8-digit suffix (older format with year-prefix)
    assert guess_server_from_doi("10.1101/2024.01.15.24301234") == "medrxiv"
    # Unparseable
    assert guess_server_from_doi("10.1101/abc") is None
    # Not bioRxiv at all
    assert guess_server_from_doi("10.1038/x") is None
    print("OK -- test_bug1_guess_server_still_handles_old_format")


# ====================================================================
# BUG 2: _normalize_surname dropped single-token particle-words like
# "Le", "La", "El" — but these are real Vietnamese / Mandarin surnames!
# ====================================================================

def test_bug2_keeps_vietnamese_surname_le():
    """Vietnamese 'Le' (Lê) is the 2nd most common Vietnamese surname.
    The old code dropped it as a 'particle word'."""
    assert step4_title_match._normalize_surname("Le") == "le"
    assert step4_title_match._normalize_surname("La") == "la"
    print("OK -- test_bug2_keeps_vietnamese_surname_le")


def test_bug2_surname_extraction_keeps_single_token_le():
    """EuropePMC authorString 'Le X' should extract 'le' as the surname."""
    surnames = step4_title_match._surnames_from_epmc_authorstring("Le X; Smith J")
    assert "le" in surnames, f"Expected 'le' in surnames, got {surnames}"
    assert "smith" in surnames
    print("OK -- test_bug2_surname_extraction_keeps_single_token_le")


def test_bug2_query_builds_with_vietnamese_first_author():
    """Article with first author 'Le' should produce a valid AUTH query
    (the old bug would result in an empty first-author surname)."""
    art = ArticleMeta(
        pmid="1", title="A long enough title for step 4",
        authors=[Author(last_name="Le"), Author(last_name="Smith")],
    )
    q = step4_title_match._build_search_query(art)
    assert q is not None
    assert 'auth:"le"' in q.lower()
    assert 'auth:"smith"' in q.lower()
    print("OK -- test_bug2_query_builds_with_vietnamese_first_author")


def test_bug2_compound_surname_van_der_berg_still_works():
    """Multi-token 'van der Berg' should still produce both 'vanderberg' and
    'berg' (stripped) for matching against either spelling."""
    surnames = step4_title_match._surnames_from_epmc_authorstring("van der Berg P")
    # Should contain the stripped tail
    assert "berg" in surnames, f"Expected 'berg' in surnames, got {surnames}"
    print("OK -- test_bug2_compound_surname_van_der_berg_still_works")


def test_bug2_de_la_cruz_extraction():
    """'de la Cruz M' should extract 'cruz' (particles stripped from the start)."""
    surnames = step4_title_match._surnames_from_epmc_authorstring("de la Cruz M")
    assert "cruz" in surnames, f"Expected 'cruz' in surnames, got {surnames}"
    print("OK -- test_bug2_de_la_cruz_extraction")


# ====================================================================
# BUG 3: step1 _try_one_server didn't defend against None elements in
# messages list — would crash with AttributeError.
# ====================================================================

def test_bug3_step1_handles_none_in_messages_list():
    """If bioRxiv returns messages=[None, ...] we should not crash."""
    fake_response = {
        "messages": [None, {"status": "no posts found"}],
        "collection": [],
    }
    with patch.object(step1_biorxiv_pubs, "http_get_json",
                      return_value=fake_response):
        # Should not raise — just return None (not found)
        result = step1_biorxiv_pubs._try_one_server("biorxiv", "10.1038/x")
    assert result is None
    print("OK -- test_bug3_step1_handles_none_in_messages_list")


# ====================================================================
# BUG 5: step1 didn't validate the record's `server` field — bioRxiv
# API may return cross-server records (e.g. /pubs/biorxiv/ → medRxiv data).
# ====================================================================

def test_bug5_step1_rejects_cross_server_record():
    """If we query /pubs/biorxiv/ but the record's preprint_server is medrxiv,
    skip it and try the other server."""
    # First call (biorxiv): returns a cross-server (medrxiv) record
    # Second call (medrxiv): returns the real record
    calls = {"n": 0}
    def fake_http(url, **kw):
        calls["n"] += 1
        if "biorxiv" in url and "medrxiv" not in url:
            # Cross-server response: queried biorxiv, got medrxiv data
            return {
                "messages": [{"status": "ok"}],
                "collection": [{
                    "preprint_doi": "10.1101/xyz",
                    "preprint_server": "medrxiv",  # ← wrong server
                }],
            }
        if "medrxiv" in url:
            # Real medrxiv response
            return {
                "messages": [{"status": "ok"}],
                "collection": [{
                    "preprint_doi": "10.1101/xyz",
                    "preprint_server": "medrxiv",
                }],
            }
        return None

    with patch.object(step1_biorxiv_pubs, "http_get_json", side_effect=fake_http):
        result = step1_biorxiv_pubs.query_biorxiv_pubs("10.1038/x")

    assert result.found
    # Should be tagged as medrxiv, not biorxiv (despite biorxiv being tried first)
    assert result.server == "medrxiv", \
        f"Expected medrxiv, got {result.server}"
    print("OK -- test_bug5_step1_rejects_cross_server_record")


def test_bug5_step1_uses_record_server_when_present():
    """When the record's server field agrees with our query, use it."""
    fake_response = {
        "messages": [{"status": "ok"}],
        "collection": [{
            "preprint_doi": "10.1101/abc",
            "preprint_server": "biorxiv",
        }],
    }
    with patch.object(step1_biorxiv_pubs, "http_get_json",
                      return_value=fake_response):
        result = step1_biorxiv_pubs.query_biorxiv_pubs("10.1038/x")
    assert result.found
    assert result.server == "biorxiv"
    print("OK -- test_bug5_step1_uses_record_server_when_present")


def test_bug5_step1_falls_back_when_no_server_field():
    """If record doesn't have a server field, use the query server."""
    fake_response = {
        "messages": [{"status": "ok"}],
        "collection": [{
            "preprint_doi": "10.1101/abc",
            # No preprint_server / server field
        }],
    }
    with patch.object(step1_biorxiv_pubs, "http_get_json",
                      return_value=fake_response):
        result = step1_biorxiv_pubs.query_biorxiv_pubs("10.1038/x")
    assert result.found
    assert result.server == "biorxiv"  # the queried server
    print("OK -- test_bug5_step1_falls_back_when_no_server_field")


# ====================================================================
# BUG 4: step5 had dead code "if '404' in str(e)" that never triggered
# because http_get_text returns None for 404 (doesn't raise).
# ====================================================================

def test_bug4_step5_caches_404_as_negative():
    """When PMC doesn't have full text (404), cache as negative result
    so we don't re-fetch on next run."""
    class FakeCache:
        def __init__(self):
            self.store = {}
        def get(self, k):
            return self.store.get(k)
        def set(self, k, v, ttl_seconds=None):
            self.store[k] = v

    cache = FakeCache()
    # http_get_text returns None on 404 (accept_404=True default)
    with patch.object(step5_pmc_fulltext, "http_get_text", return_value=None):
        result = step5_pmc_fulltext.fetch_pmc_full_text("PMC99999", cache=cache)

    assert result is None
    # Negative result should be cached
    assert any("pmc_fulltext" in k for k in cache.store.keys()), \
        f"Expected pmc_fulltext key in cache, got {list(cache.store.keys())}"
    print("OK -- test_bug4_step5_caches_404_as_negative")


def test_bug4_step5_does_not_cache_transient_errors():
    """5xx persistent errors after retries should NOT be cached as
    negative (might be transient — let next run retry)."""
    from biorxiv_finder.http_utils import HttpError

    class FakeCache:
        def __init__(self):
            self.store = {}
            self.set_called = 0
        def get(self, k):
            return self.store.get(k)
        def set(self, k, v, ttl_seconds=None):
            self.set_called += 1
            self.store[k] = v

    cache = FakeCache()

    def raise_error(url, **kw):
        raise HttpError("HTTP 500 on something", status=500)

    with patch.object(step5_pmc_fulltext, "http_get_text", side_effect=raise_error):
        result = step5_pmc_fulltext.fetch_pmc_full_text("PMC12345", cache=cache)

    assert result is None
    # No cache write — let next attempt retry
    assert cache.set_called == 0, \
        f"5xx should not be cached, but cache.set was called {cache.set_called} times"
    print("OK -- test_bug4_step5_does_not_cache_transient_errors")


if __name__ == "__main__":
    test_bug1_guess_server_handles_medrxiv_new_prefix()
    test_bug1_guess_server_still_handles_old_format()
    test_bug2_keeps_vietnamese_surname_le()
    test_bug2_surname_extraction_keeps_single_token_le()
    test_bug2_query_builds_with_vietnamese_first_author()
    test_bug2_compound_surname_van_der_berg_still_works()
    test_bug2_de_la_cruz_extraction()
    test_bug3_step1_handles_none_in_messages_list()
    test_bug5_step1_rejects_cross_server_record()
    test_bug5_step1_uses_record_server_when_present()
    test_bug5_step1_falls_back_when_no_server_field()
    test_bug4_step5_caches_404_as_negative()
    test_bug4_step5_does_not_cache_transient_errors()
    print("\nAll bug-fix tests passed.")
