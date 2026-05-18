"""Tests for the DOI-shape heuristic and cache schema versioning."""
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder import server_detection, step2_crossref
from biorxiv_finder.cache import FileCache, CACHE_SCHEMA_VERSION
from biorxiv_finder.server_detection import guess_server_from_doi


# ---------- guess_server_from_doi ----------

def test_guess_biorxiv_from_6digit_suffix():
    assert guess_server_from_doi("10.1101/2023.09.14.557558") == "biorxiv"
    assert guess_server_from_doi("10.1101/2024.01.15.575889") == "biorxiv"
    print("OK -- test_guess_biorxiv_from_6digit_suffix")


def test_guess_medrxiv_from_8digit_suffix():
    assert guess_server_from_doi("10.1101/2024.06.20.24309876") == "medrxiv"
    assert guess_server_from_doi("10.1101/2024.07.30.24311252") == "medrxiv"
    assert guess_server_from_doi("10.1101/2020.05.12.20098616") == "medrxiv"
    print("OK -- test_guess_medrxiv_from_8digit_suffix")


def test_guess_returns_none_for_unrecognized_shapes():
    # Not a bioRxiv DOI at all
    assert guess_server_from_doi("10.1038/nature12345") is None
    # bioRxiv prefix but wrong shape (no dot-separated date)
    assert guess_server_from_doi("10.1101/12345") is None
    # Suffix not all digits
    assert guess_server_from_doi("10.1101/2024.01.15.abc123") is None
    # Unusual suffix length
    assert guess_server_from_doi("10.1101/2024.01.15.1234567") is None  # 7 digits
    # Empty / None
    assert guess_server_from_doi("") is None
    assert guess_server_from_doi(None) is None
    print("OK -- test_guess_returns_none_for_unrecognized_shapes")


def test_guess_case_insensitive():
    assert guess_server_from_doi("10.1101/2024.06.20.24309876") == "medrxiv"
    # Uppercase still works (DOIs are case-insensitive)
    assert guess_server_from_doi("10.1101/2024.06.20.24309876".upper()) == "medrxiv"
    print("OK -- test_guess_case_insensitive")


# ---------- step2 uses heuristic when API fails ----------

def test_step2_uses_heuristic_when_detect_server_fails():
    """When detect_server returns None (API issue), step2 should use the
    DOI-shape heuristic instead of blindly defaulting to 'biorxiv'."""
    crossref_response = {
        "message": {
            "DOI": "10.1056/NEJMoa1234567",
            "relation": {
                "has-preprint": [
                    {"id-type": "doi", "id": "10.1101/2024.06.20.24309876"}
                ]
            }
        }
    }
    with patch.object(step2_crossref, "http_get_json",
                      return_value=crossref_response), \
         patch.object(step2_crossref, "detect_server", return_value=None):
        r = step2_crossref.query_crossref("10.1056/NEJMoa1234567", cache=None)

    assert r.found
    assert r.biorxiv_doi == "10.1101/2024.06.20.24309876"
    assert r.server == "medrxiv", \
        f"Should heuristically pick medrxiv from 8-digit suffix, got {r.server}"
    assert r.raw.get("server_source") == "doi_shape_heuristic"
    print("OK -- test_step2_uses_heuristic_when_detect_server_fails")


def test_step2_falls_back_to_biorxiv_when_no_heuristic_match():
    """If detect_server fails AND the DOI shape is ambiguous, last-resort
    fallback to biorxiv (least bad guess for unknown shape)."""
    crossref_response = {
        "message": {
            "relation": {"has-preprint": [
                {"id-type": "doi", "id": "10.1101/some-weird-shape"}
            ]}
        }
    }
    with patch.object(step2_crossref, "http_get_json",
                      return_value=crossref_response), \
         patch.object(step2_crossref, "detect_server", return_value=None):
        r = step2_crossref.query_crossref("10.1234/x", cache=None)

    assert r.found
    assert r.server == "biorxiv"
    assert r.raw.get("server_source") == "default_fallback"
    print("OK -- test_step2_falls_back_to_biorxiv_when_no_heuristic_match")


def test_step2_prefers_real_detection_over_heuristic():
    """When detect_server returns a real answer, use it — heuristic is fallback only."""
    crossref_response = {
        "message": {
            "relation": {"has-preprint": [
                # Shape suggests medrxiv (8 digits), but pretend detect_server
                # authoritatively says it's biorxiv for this test
                {"id-type": "doi", "id": "10.1101/2024.06.20.24309876"}
            ]}
        }
    }
    with patch.object(step2_crossref, "http_get_json",
                      return_value=crossref_response), \
         patch.object(step2_crossref, "detect_server", return_value="biorxiv"):
        r = step2_crossref.query_crossref("10.1234/x", cache=None)

    assert r.found
    assert r.server == "biorxiv"  # detect_server wins
    assert r.raw.get("server_source") == "detect_server"
    print("OK -- test_step2_prefers_real_detection_over_heuristic")


# ---------- Cache schema versioning ----------

def test_cache_schema_versioning_invalidates_old_data():
    """If we 'roll back' the schema version, old entries become invisible."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = FileCache(tmp)
        cache.set("test_key", "test_value", ttl_seconds=86400)
        assert cache.get("test_key") == "test_value"

        # Simulate a schema bump by hand-writing an entry with an old schema
        import biorxiv_finder.cache as cmod
        original = cmod.CACHE_SCHEMA_VERSION
        try:
            # Write a value under a "future" version that the current code
            # doesn't recognize.
            cmod.CACHE_SCHEMA_VERSION = 999
            cache.set("future_key", "future_value", ttl_seconds=86400)
            assert cache.get("future_key") == "future_value"

            # Now reset to original — the v999 entry should now be invisible
            cmod.CACHE_SCHEMA_VERSION = original
            assert cache.get("future_key") is None, \
                "Old-schema entry should be invisible after version bump"

            # But the original v1 entry should still work (was written with current ver)
            # — actually, it was written with `original`, which is current, so OK.
            assert cache.get("test_key") == "test_value"
        finally:
            cmod.CACHE_SCHEMA_VERSION = original
    print("OK -- test_cache_schema_versioning_invalidates_old_data")


def test_cache_current_schema_version_is_documented():
    """Sanity: schema version is a positive int. Bumping it is intentional."""
    assert isinstance(CACHE_SCHEMA_VERSION, int)
    assert CACHE_SCHEMA_VERSION >= 2, \
        f"Schema version should be ≥2 after URL-encoding bug fix, got {CACHE_SCHEMA_VERSION}"
    print("OK -- test_cache_current_schema_version_is_documented")


if __name__ == "__main__":
    test_guess_biorxiv_from_6digit_suffix()
    test_guess_medrxiv_from_8digit_suffix()
    test_guess_returns_none_for_unrecognized_shapes()
    test_guess_case_insensitive()
    test_step2_uses_heuristic_when_detect_server_fails()
    test_step2_falls_back_to_biorxiv_when_no_heuristic_match()
    test_step2_prefers_real_detection_over_heuristic()
    test_cache_schema_versioning_invalidates_old_data()
    test_cache_current_schema_version_is_documented()
    print("\nAll heuristic & cache tests passed.")
