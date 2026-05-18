"""medRxiv-specific tests.

Verifies:
- detect_server returns "biorxiv" vs "medrxiv" correctly based on which
  details endpoint responds
- Step 1 propagates server="medrxiv" when only medrxiv pubs endpoint hits
- Step 2 (crossref) returns server="medrxiv" when detect_server says so
- Step 3 (europepmc) returns server="medrxiv" when detect_server says so
- detect_server falls back to None when neither server has the DOI
- is_biorxiv_or_medrxiv_doi accepts both prefixes
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biorxiv_finder import (
    server_detection,
    step1_biorxiv_pubs,
    step2_crossref,
    step3_europepmc,
    pipeline,
)
from biorxiv_finder.cache import FileCache
from biorxiv_finder.models import ArticleMeta, StepResult


# ----------------------------------------------------------------
# is_biorxiv_or_medrxiv_doi
# ----------------------------------------------------------------
def test_doi_prefix_recognition():
    assert server_detection.is_biorxiv_or_medrxiv_doi("10.1101/2023.05.15.541234")
    assert server_detection.is_biorxiv_or_medrxiv_doi("10.64898/2024.01.01.000001")
    assert server_detection.is_biorxiv_or_medrxiv_doi("10.1101/2024.06.20.24309876")  # medRxiv-style
    assert not server_detection.is_biorxiv_or_medrxiv_doi("10.1038/s41591-024-12345")
    assert not server_detection.is_biorxiv_or_medrxiv_doi("")
    assert not server_detection.is_biorxiv_or_medrxiv_doi(None)
    print("OK -- test_doi_prefix_recognition")


# ----------------------------------------------------------------
# detect_server
# ----------------------------------------------------------------
def test_detect_server_picks_biorxiv():
    """When the biorxiv details endpoint hits and medrxiv doesn't."""
    def fake_fetch_details(server, doi):
        return {"doi": doi} if server == "biorxiv" else None
    with patch.object(server_detection, "_fetch_details", side_effect=fake_fetch_details):
        result = server_detection.detect_server("10.1101/2023.05.15.541234")
    assert result == "biorxiv", f"got {result!r}"
    print("OK -- test_detect_server_picks_biorxiv")


def test_detect_server_picks_medrxiv():
    """When only the medrxiv details endpoint hits."""
    def fake_fetch_details(server, doi):
        return {"doi": doi} if server == "medrxiv" else None
    with patch.object(server_detection, "_fetch_details", side_effect=fake_fetch_details):
        result = server_detection.detect_server("10.1101/2024.06.20.24309876")
    assert result == "medrxiv", f"got {result!r}"
    print("OK -- test_detect_server_picks_medrxiv")


def test_detect_server_neither_hits():
    """When neither endpoint has the DOI (e.g. invalid / withdrawn)."""
    with patch.object(server_detection, "_fetch_details", return_value=None):
        result = server_detection.detect_server("10.1101/2099.99.99.999999")
    assert result is None
    print("OK -- test_detect_server_neither_hits")


def test_detect_server_empty_input():
    assert server_detection.detect_server("") is None
    assert server_detection.detect_server(None) is None
    print("OK -- test_detect_server_empty_input")


def test_detect_server_caches():
    """Once decided, cache should serve subsequent calls without HTTP."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = FileCache(tmp)

        call_count = {"n": 0}
        def counting(server, doi):
            call_count["n"] += 1
            return {"doi": doi} if server == "medrxiv" else None

        with patch.object(server_detection, "_fetch_details", side_effect=counting):
            r1 = server_detection.detect_server("10.1101/some.doi", cache=cache)
            r2 = server_detection.detect_server("10.1101/some.doi", cache=cache)
            r3 = server_detection.detect_server("10.1101/some.doi", cache=cache)
        assert r1 == r2 == r3 == "medrxiv"
        # First call: biorxiv miss (1) + medrxiv hit (2). Subsequent calls: 0 HTTP.
        assert call_count["n"] == 2, f"expected 2 HTTP calls, got {call_count['n']}"
    print("OK -- test_detect_server_caches")


def test_detect_server_caches_negative():
    """A 'not on either server' result should also be cached."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = FileCache(tmp)
        call_count = {"n": 0}
        def always_miss(server, doi):
            call_count["n"] += 1
            return None

        with patch.object(server_detection, "_fetch_details", side_effect=always_miss):
            r1 = server_detection.detect_server("10.1101/withdrawn.doi", cache=cache)
            r2 = server_detection.detect_server("10.1101/withdrawn.doi", cache=cache)
        assert r1 is None and r2 is None
        # First call: 2 misses (biorxiv + medrxiv). Second call: 0 (cached).
        assert call_count["n"] == 2, f"expected 2 HTTP calls, got {call_count['n']}"
    print("OK -- test_detect_server_caches_negative")


# ----------------------------------------------------------------
# Step 1 with medRxiv
# ----------------------------------------------------------------
def test_step1_returns_medrxiv_when_only_medrxiv_hits():
    """biorxiv pubs misses, medrxiv pubs hits → res.server == 'medrxiv'."""
    def fake_try_one_server(server, doi):
        if server == "medrxiv":
            return {
                "preprint_doi": "10.1101/2024.06.20.24309876",
                "preprint_title": "medRxiv test paper",
                "preprint_server": "medrxiv",
            }
        return None  # biorxiv miss

    with patch.object(step1_biorxiv_pubs, "_try_one_server", side_effect=fake_try_one_server):
        r = step1_biorxiv_pubs.query_biorxiv_pubs("10.1056/NEJMoa1234567")
    assert r.found
    assert r.server == "medrxiv", f"got server={r.server!r}"
    assert r.biorxiv_doi == "10.1101/2024.06.20.24309876"
    print("OK -- test_step1_returns_medrxiv_when_only_medrxiv_hits")


def test_step1_returns_biorxiv_when_biorxiv_hits():
    """biorxiv pubs hits first → res.server == 'biorxiv' (and medrxiv not tried)."""
    call_log = []
    def fake_try_one_server(server, doi):
        call_log.append(server)
        if server == "biorxiv":
            return {"preprint_doi": "10.1101/2023.05.15.541234", "preprint_server": "biorxiv"}
        return None

    with patch.object(step1_biorxiv_pubs, "_try_one_server", side_effect=fake_try_one_server):
        r = step1_biorxiv_pubs.query_biorxiv_pubs("10.1038/s41586-024-99999")
    assert r.found
    assert r.server == "biorxiv"
    # medrxiv should not have been tried (short-circuit)
    assert call_log == ["biorxiv"], f"unexpected call order: {call_log}"
    print("OK -- test_step1_returns_biorxiv_when_biorxiv_hits")


# ----------------------------------------------------------------
# Step 2 with detect_server
# ----------------------------------------------------------------
def test_step2_returns_medrxiv_via_detect():
    """CrossRef gives us 10.1101/* DOI; detect_server picks medrxiv."""
    crossref_response = {
        "message": {
            "DOI": "10.1056/NEJMoa1234567",
            "relation": {
                "has-preprint": [
                    {"id-type": "doi", "id": "10.1101/2024.06.20.24309876",
                     "asserted-by": "subject"}
                ]
            }
        }
    }
    with patch.object(step2_crossref, "http_get_json", return_value=crossref_response), \
         patch.object(step2_crossref, "detect_server", return_value="medrxiv") as m_det:
        r = step2_crossref.query_crossref("10.1056/NEJMoa1234567")

    assert r.found
    assert r.server == "medrxiv", f"got {r.server!r}"
    assert r.biorxiv_doi == "10.1101/2024.06.20.24309876"
    m_det.assert_called_once()
    print("OK -- test_step2_returns_medrxiv_via_detect")


def test_step2_falls_back_to_biorxiv_when_detect_returns_none():
    """If both detect servers fail, we still return a result but default to biorxiv."""
    crossref_response = {
        "message": {
            "relation": {
                "has-preprint": [
                    {"id-type": "doi", "id": "10.1101/test.doi"}
                ]
            }
        }
    }
    with patch.object(step2_crossref, "http_get_json", return_value=crossref_response), \
         patch.object(step2_crossref, "detect_server", return_value=None):
        r = step2_crossref.query_crossref("10.9999/test")
    assert r.found
    assert r.server == "biorxiv", f"got {r.server!r}"  # Defensive default
    print("OK -- test_step2_falls_back_to_biorxiv_when_detect_returns_none")


# ----------------------------------------------------------------
# Step 3 with detect_server
# ----------------------------------------------------------------
def test_step3_returns_medrxiv_via_detect():
    """EuropePMC commentCorrectionList yields a 10.1101 DOI; the candidate
    lookup finds it on medRxiv (not bioRxiv).
    """
    epmc_response = {
        "resultList": {
            "result": [{
                "id": "98765432",
                "doi": "10.1056/NEJMoa1234567",
                "commentCorrectionList": {
                    "commentCorrection": [{
                        "type": "Preprint of",
                        "reference": "medRxiv 10.1101/2024.06.20.24309876 2024",
                    }]
                }
            }]
        }
    }
    # fetch_details_any_server returns (server, details) — simulate the
    # candidate being found on medRxiv with the right `published` field.
    fake_details = {"doi": "10.1101/2024.06.20.24309876",
                    "published": "10.1056/NEJMoa1234567"}
    with patch.object(step3_europepmc, "http_get_json", return_value=epmc_response), \
         patch.object(step3_europepmc, "fetch_details_any_server",
                      return_value=("medrxiv", fake_details)):
        r = step3_europepmc.query_europe_pmc(
            "98765432", input_doi="10.1056/NEJMoa1234567")
    assert r.found
    assert r.server == "medrxiv", f"got {r.server!r}"
    assert r.biorxiv_doi == "10.1101/2024.06.20.24309876"
    print("OK -- test_step3_returns_medrxiv_via_detect")


# ----------------------------------------------------------------
# End-to-end: pipeline preserves server across all 3 steps
# ----------------------------------------------------------------
def test_pipeline_propagates_medrxiv_server():
    """Step 1 returns medrxiv → MatchResult.server == medrxiv."""
    art = ArticleMeta(pmid="55555", doi="10.1056/NEJMoa1234567",
                      title="Clinical study", abstract="...")

    mock1 = MagicMock(return_value=StepResult(
        step_name="biorxiv_pubs", tried=True, found=True,
        biorxiv_doi="10.1101/2024.06.20.24309876", server="medrxiv",
    ))
    mock2 = MagicMock(return_value=StepResult(step_name="crossref", tried=True, found=False))
    mock3 = MagicMock(return_value=StepResult(step_name="europepmc", tried=True, found=False))

    with patch.object(pipeline, "query_biorxiv_pubs", mock1), \
         patch.object(pipeline, "query_crossref", mock2), \
         patch.object(pipeline, "query_europe_pmc", mock3):
        r = pipeline.find_biorxiv_for_article(art, cache=None)

    assert r.found
    assert r.server == "medrxiv", f"pipeline lost server info: {r.server!r}"
    assert r.matched_via == "biorxiv_pubs"
    print("OK -- test_pipeline_propagates_medrxiv_server")


def test_pipeline_step2_medrxiv_path():
    """Pipeline: step1 miss → step2 hits with medrxiv → MatchResult is medrxiv."""
    art = ArticleMeta(pmid="55555", doi="10.1056/NEJMoa1234567",
                      title="Test", abstract="...")
    mock1 = MagicMock(return_value=StepResult(step_name="biorxiv_pubs", tried=True, found=False))
    mock2 = MagicMock(return_value=StepResult(
        step_name="crossref", tried=True, found=True,
        biorxiv_doi="10.1101/aaa.bbb.ccc", server="medrxiv",
    ))
    mock3 = MagicMock(return_value=StepResult(step_name="europepmc", tried=True, found=False))

    with patch.object(pipeline, "query_biorxiv_pubs", mock1), \
         patch.object(pipeline, "query_crossref", mock2), \
         patch.object(pipeline, "query_europe_pmc", mock3):
        r = pipeline.find_biorxiv_for_article(art, cache=None)

    assert r.found
    assert r.server == "medrxiv"
    assert r.matched_via == "crossref"
    print("OK -- test_pipeline_step2_medrxiv_path")


def test_fetch_details_rejects_wrong_server_response():
    """Critical: if /details/biorxiv/{doi} returns a record whose `server`
    field says 'medrxiv', we must REJECT it. This catches the case where
    bioRxiv's API serves cross-server data (the real cause of medRxiv DOIs
    being mislabeled as biorxiv).
    """
    # Simulate the buggy behavior: bioRxiv endpoint returns medRxiv data
    biorxiv_returns_medrxiv = {
        "messages": [{"status": "ok"}],
        "collection": [{
            "doi": "10.1101/2024.07.30.24311252",
            "title": "Some medical paper",
            "server": "medrxiv",   # ← truth is in here
            "published": "10.1234/something",
        }],
    }

    with patch.object(server_detection, "http_get_json",
                      return_value=biorxiv_returns_medrxiv):
        # Querying /details/biorxiv/... — should return None because the
        # record's server field says "medrxiv", not "biorxiv".
        result = server_detection._fetch_details("biorxiv",
                                                 "10.1101/2024.07.30.24311252")
    assert result is None, \
        f"Should reject cross-server response; got {result}"
    print("OK -- test_fetch_details_rejects_wrong_server_response")


def test_fetch_details_any_server_finds_medrxiv_despite_lenient_biorxiv():
    """End-to-end: even if the biorxiv endpoint lies and returns medRxiv data,
    fetch_details_any_server correctly identifies it as medRxiv."""
    # Both endpoints return data, but server field disagrees with URL
    medrxiv_record = {
        "doi": "10.1101/2024.07.30.24311252",
        "title": "Medical paper",
        "server": "medrxiv",
        "published": "10.1234/something",
    }

    def fake_http(url, **kw):
        # bioRxiv endpoint lenient: returns medrxiv record
        # medRxiv endpoint correct: returns same medrxiv record
        return {"messages": [{"status": "ok"}],
                "collection": [medrxiv_record]}

    with patch.object(server_detection, "http_get_json", side_effect=fake_http):
        result = server_detection.fetch_details_any_server(
            "10.1101/2024.07.30.24311252", cache=None)

    assert result is not None
    server, details = result
    assert server == "medrxiv", \
        f"Should resolve to medrxiv via server-field validation, got {server!r}"
    assert details["doi"] == "10.1101/2024.07.30.24311252"
    print("OK -- test_fetch_details_any_server_finds_medrxiv_despite_lenient_biorxiv")


if __name__ == "__main__":
    test_doi_prefix_recognition()
    test_detect_server_picks_biorxiv()
    test_detect_server_picks_medrxiv()
    test_detect_server_neither_hits()
    test_detect_server_empty_input()
    test_detect_server_caches()
    test_detect_server_caches_negative()
    test_fetch_details_rejects_wrong_server_response()
    test_fetch_details_any_server_finds_medrxiv_despite_lenient_biorxiv()
    test_step1_returns_medrxiv_when_only_medrxiv_hits()
    test_step1_returns_biorxiv_when_biorxiv_hits()
    test_step2_returns_medrxiv_via_detect()
    test_step2_falls_back_to_biorxiv_when_detect_returns_none()
    test_step3_returns_medrxiv_via_detect()
    test_pipeline_propagates_medrxiv_server()
    test_pipeline_step2_medrxiv_path()
    print("\nAll medRxiv tests passed.")
