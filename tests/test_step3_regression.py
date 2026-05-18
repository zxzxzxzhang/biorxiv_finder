"""Regression tests for the step3 false-positive bug.

The original step3 had a fallback that searched EuropePMC's preprint corpus
using `(REFLIST:"{pmid}" OR PUBMEDID:{pmid}) AND SRC:PPR`. The REFLIST clause
has REVERSE semantics — it returned preprints whose REFERENCE LIST contains
the PMID (i.e., preprints that cite this article), NOT the preprint OF the
article. The bug caused multiple unrelated PMIDs to "match" the same popular
preprint that happened to cite them all.

These tests ensure:
  1. When EuropePMC returns NO commentCorrectionList, step3 returns miss
     (no text-search fallback).
  2. When a preprint candidate's `published` DOI on bioRxiv doesn't match
     the input article's DOI, the candidate is REJECTED.
  3. When a preprint candidate's `published` DOI matches the input DOI,
     the candidate is accepted.
  4. When EXT_ID is provided instead of DOI, it is resolved correctly.
  5. Only items with type containing "preprint" are considered.
  6. Both bioRxiv AND medRxiv are tried when looking up a candidate —
     if it's on medRxiv but not bioRxiv, we still find it.
"""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder.step3_europepmc import (
    query_europe_pmc,
    _extract_preprint_candidates,
)


# ---------- _extract_preprint_candidates unit tests ----------

def test_extract_preprint_filters_non_preprint_types():
    """Only items with 'preprint' in type should be candidates."""
    article = {
        "commentCorrectionList": {
            "commentCorrection": [
                {"type": "Erratum in", "id": "PMC123", "source": "MED"},
                {"type": "Comment in", "id": "PMC456", "source": "MED"},
                {"type": "Update of", "id": "PMC789", "source": "MED"},
            ]
        }
    }
    candidates = _extract_preprint_candidates(article)
    assert candidates == [], f"Expected [], got {candidates}"
    print("OK -- test_extract_preprint_filters_non_preprint_types")


def test_extract_preprint_picks_direct_doi():
    """If `id` is a bioRxiv DOI, use it directly."""
    article = {
        "commentCorrectionList": {
            "commentCorrection": [
                {"type": "Preprint of", "id": "10.1101/2024.01.15.575889",
                 "source": "PPR"},
            ]
        }
    }
    candidates = _extract_preprint_candidates(article)
    assert len(candidates) == 1
    assert candidates[0]["doi"] == "10.1101/2024.01.15.575889"
    assert candidates[0]["ext_id"] == ""
    print("OK -- test_extract_preprint_picks_direct_doi")


def test_extract_preprint_picks_ppr_extid():
    """If `id` is a PPR EXT_ID, capture it for later resolution."""
    article = {
        "commentCorrectionList": {
            "commentCorrection": [
                {"type": "Preprint of", "id": "PPR589612", "source": "PPR"},
            ]
        }
    }
    candidates = _extract_preprint_candidates(article)
    assert len(candidates) == 1
    assert candidates[0]["doi"] == ""
    assert candidates[0]["ext_id"] == "PPR589612"
    print("OK -- test_extract_preprint_picks_ppr_extid")


def test_extract_preprint_picks_doi_from_reference_text():
    """If only `reference` text has a bioRxiv DOI, extract it."""
    article = {
        "commentCorrectionList": {
            "commentCorrection": [
                {"type": "Preprint",
                 "id": "12345678",   # PMID-like, not useful
                 "source": "MED",
                 "reference": "Smith et al. bioRxiv 10.1101/2023.05.10.540123; 2023."},
            ]
        }
    }
    candidates = _extract_preprint_candidates(article)
    assert len(candidates) == 1
    assert candidates[0]["doi"] == "10.1101/2023.05.10.540123"
    print("OK -- test_extract_preprint_picks_doi_from_reference_text")


# ---------- query_europe_pmc integration tests with mocks ----------

def _make_epmc_response(comment_correction_items=None):
    """Build a fake EuropePMC /search response."""
    article = {"id": "12345678", "doi": "10.1234/article"}
    if comment_correction_items is not None:
        article["commentCorrectionList"] = {
            "commentCorrection": comment_correction_items
        }
    return {"resultList": {"result": [article]}}


def test_step3_no_comments_returns_miss_no_text_fallback():
    """The bug we're fixing: when commentCorrectionList is absent, do NOT
    fall back to a text search that returns wrong preprints. Return miss.
    """
    epmc_response = _make_epmc_response(comment_correction_items=None)

    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response) as mock_http, \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server") as mock_fetch:
        result = query_europe_pmc("36314060", cache=None,
                                  input_doi="10.1234/article")

    assert not result.found, f"Should not find anything; got {result.biorxiv_doi}"
    # Confirm there was NO second HTTP call (the buggy fallback would make one)
    assert mock_http.call_count == 1, \
        f"Expected exactly 1 HTTP call (no text fallback), got {mock_http.call_count}"
    # No candidates → fetch_details_any_server should not have been called
    assert mock_fetch.call_count == 0
    print("OK -- test_step3_no_comments_returns_miss_no_text_fallback")


def test_step3_rejects_candidate_with_mismatched_published_doi():
    """If bioRxiv says the preprint's `published` field is some other DOI,
    REJECT the candidate. This catches the case where step3 returns a popular
    preprint that happens to cite our PMID.
    """
    epmc_response = _make_epmc_response([
        {"type": "Preprint of", "id": "10.1101/2023.09.14.557558",
         "source": "PPR"},
    ])

    fake_details = {"doi": "10.1101/2023.09.14.557558",
                    "published": "10.9999/some-other-article"}
    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response), \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server",
               return_value=("biorxiv", fake_details)):
        result = query_europe_pmc("36314060", cache=None,
                                  input_doi="10.1234/our-article")

    assert not result.found, \
        f"Should reject mismatched-published preprint; got {result.biorxiv_doi}"
    assert result.raw and result.raw.get("all_rejected") is True
    tried = result.raw.get("tried", [])
    assert any(t.get("result") == "rejected" for t in tried), \
        f"Expected at least one 'rejected' entry in tried, got {tried}"
    print("OK -- test_step3_rejects_candidate_with_mismatched_published_doi")


def test_step3_accepts_candidate_with_matching_published_doi():
    """When bioRxiv's `published` field matches input DOI, accept."""
    epmc_response = _make_epmc_response([
        {"type": "Preprint of", "id": "10.1101/2024.01.15.575889",
         "source": "PPR"},
    ])

    fake_details = {"doi": "10.1101/2024.01.15.575889",
                    "published": "10.1234/Our-Article"}  # case-insensitive
    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response), \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server",
               return_value=("biorxiv", fake_details)):
        result = query_europe_pmc("36314060", cache=None,
                                  input_doi="10.1234/our-article")

    assert result.found
    assert result.biorxiv_doi == "10.1101/2024.01.15.575889"
    assert result.server == "biorxiv"
    assert result.raw.get("reverse_matched") is True
    print("OK -- test_step3_accepts_candidate_with_matching_published_doi")


def test_step3_accepts_medrxiv_candidate():
    """Critical: when the candidate is on medRxiv (not bioRxiv), still find
    and accept it. This validates that step3 looks at BOTH servers, not
    just bioRxiv."""
    epmc_response = _make_epmc_response([
        {"type": "Preprint of", "id": "10.1101/2024.06.20.24309876",
         "source": "PPR"},
    ])

    fake_details = {"doi": "10.1101/2024.06.20.24309876",
                    "published": "10.1056/NEJMoa1234567"}
    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response), \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server",
               return_value=("medrxiv", fake_details)) as mock_fetch:
        result = query_europe_pmc("98765432", cache=None,
                                  input_doi="10.1056/NEJMoa1234567")

    assert result.found
    assert result.biorxiv_doi == "10.1101/2024.06.20.24309876"
    assert result.server == "medrxiv", \
        f"medRxiv candidate should set server=medrxiv, got {result.server!r}"
    assert mock_fetch.call_count == 1
    print("OK -- test_step3_accepts_medrxiv_candidate")


def test_step3_accepts_when_biorxiv_published_field_empty():
    """If bioRxiv has no `published` field, can't strictly verify — accept,
    relying on the structured commentCorrection link from EuropePMC.
    """
    epmc_response = _make_epmc_response([
        {"type": "Preprint of", "id": "10.1101/2024.01.15.575889",
         "source": "PPR"},
    ])

    fake_details = {"doi": "10.1101/2024.01.15.575889", "published": "NA"}
    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response), \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server",
               return_value=("biorxiv", fake_details)):
        result = query_europe_pmc("36314060", cache=None,
                                  input_doi="10.1234/our-article")

    assert result.found
    assert result.biorxiv_doi == "10.1101/2024.01.15.575889"
    # reverse_matched should be None (couldn't verify)
    assert result.raw.get("reverse_matched") is None
    print("OK -- test_step3_accepts_when_biorxiv_published_field_empty")


def test_step3_accepts_when_input_doi_unknown():
    """If we don't have the article's DOI to compare against, still accept
    the candidate (best effort)."""
    epmc_response = _make_epmc_response([
        {"type": "Preprint of", "id": "10.1101/2024.01.15.575889",
         "source": "PPR"},
    ])

    fake_details = {"doi": "10.1101/2024.01.15.575889",
                    "published": "10.1234/some-doi"}
    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response), \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server",
               return_value=("biorxiv", fake_details)):
        result = query_europe_pmc("36314060", cache=None, input_doi=None)

    assert result.found
    print("OK -- test_step3_accepts_when_input_doi_unknown")


def test_step3_rejects_when_neither_server_has_doi():
    """If the candidate DOI is on neither bioRxiv nor medRxiv, reject.
    fetch_details_any_server returns None in this case."""
    epmc_response = _make_epmc_response([
        {"type": "Preprint of", "id": "10.1101/9999.99.99.999999",
         "source": "PPR"},
    ])

    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response), \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server",
               return_value=None) as mock_fetch:
        result = query_europe_pmc("36314060", cache=None,
                                  input_doi="10.1234/our-article")

    assert not result.found
    # fetch_details_any_server was called once (and returned None for both servers)
    assert mock_fetch.call_count == 1
    print("OK -- test_step3_rejects_when_neither_server_has_doi")


def test_step3_resolves_ext_id_to_doi():
    """If candidate is an EXT_ID, resolve it via EuropePMC EXT_ID lookup."""
    main_response = _make_epmc_response([
        {"type": "Preprint of", "id": "PPR589612", "source": "PPR"},
    ])
    extid_response = {"resultList": {"result": [
        {"doi": "10.1101/2024.01.15.575889"}
    ]}}

    def fake_http(url, **kw):
        if "PPR589612" in url:
            return extid_response
        return main_response

    fake_details = {"doi": "10.1101/2024.01.15.575889",
                    "published": "10.1234/our-article"}
    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               side_effect=fake_http), \
         patch("biorxiv_finder.step3_europepmc.fetch_details_any_server",
               return_value=("biorxiv", fake_details)):
        result = query_europe_pmc("36314060", cache=None,
                                  input_doi="10.1234/our-article")

    assert result.found
    assert result.biorxiv_doi == "10.1101/2024.01.15.575889"
    print("OK -- test_step3_resolves_ext_id_to_doi")


# ---------- The crucial multi-PMID regression case ----------

def test_step3_does_not_match_multiple_pmids_to_same_unrelated_preprint():
    """The actual bug we observed: 4 unrelated PMIDs all "matched" to the
    same popular preprint via the bad REFLIST fallback. Now that the fallback
    is removed, PMIDs with no commentCorrectionList just return miss — they
    can never share a wrong DOI.
    """
    # Simulate 4 different published articles, NONE of which have a
    # commentCorrectionList (the original failure mode).
    epmc_response = _make_epmc_response(comment_correction_items=None)

    with patch("biorxiv_finder.step3_europepmc.http_get_json",
               return_value=epmc_response):
        r1 = query_europe_pmc("36314060", cache=None,
                              input_doi="10.1234/article-a")
        r2 = query_europe_pmc("36369796", cache=None,
                              input_doi="10.1234/article-b")
        r3 = query_europe_pmc("36368925", cache=None,
                              input_doi="10.1234/article-c")
        r4 = query_europe_pmc("36510756", cache=None,
                              input_doi="10.1234/article-d")

    # Critical assertion: NONE of them should be found
    for r, pmid in [(r1, "36314060"), (r2, "36369796"),
                    (r3, "36368925"), (r4, "36510756")]:
        assert not r.found, \
            f"PMID {pmid} should not have matched anything; got {r.biorxiv_doi}"
    print("OK -- test_step3_does_not_match_multiple_pmids_to_same_unrelated_preprint")


# ---------- Integration test for fetch_details_any_server itself ----------

def test_fetch_details_any_server_tries_both_when_first_misses():
    """Confirm that fetch_details_any_server actually tries medRxiv after
    bioRxiv misses (the user's concern: 'shouldn't we look on both?')."""
    from biorxiv_finder import server_detection

    call_order = []
    def fake_fetch(server, doi):
        call_order.append(server)
        return {"doi": doi, "published": "10.1234/x"} if server == "medrxiv" else None

    with patch.object(server_detection, "_fetch_details", side_effect=fake_fetch):
        result = server_detection.fetch_details_any_server(
            "10.1101/2024.06.20.24309876", cache=None)

    assert result is not None
    server, details = result
    assert server == "medrxiv"
    assert call_order == ["biorxiv", "medrxiv"], \
        f"Should try bioRxiv THEN medRxiv, got {call_order}"
    print("OK -- test_fetch_details_any_server_tries_both_when_first_misses")


if __name__ == "__main__":
    test_extract_preprint_filters_non_preprint_types()
    test_extract_preprint_picks_direct_doi()
    test_extract_preprint_picks_ppr_extid()
    test_extract_preprint_picks_doi_from_reference_text()
    test_step3_no_comments_returns_miss_no_text_fallback()
    test_step3_rejects_candidate_with_mismatched_published_doi()
    test_step3_accepts_candidate_with_matching_published_doi()
    test_step3_accepts_medrxiv_candidate()
    test_step3_accepts_when_biorxiv_published_field_empty()
    test_step3_accepts_when_input_doi_unknown()
    test_step3_rejects_when_neither_server_has_doi()
    test_step3_resolves_ext_id_to_doi()
    test_step3_does_not_match_multiple_pmids_to_same_unrelated_preprint()
    test_fetch_details_any_server_tries_both_when_first_misses()
    print("\nAll step3 regression tests passed.")
