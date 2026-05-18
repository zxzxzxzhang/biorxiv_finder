"""Offline test: pipeline short-circuit logic with mocked HTTP layer.

Verifies:
- Step 1 hit short-circuits Steps 2 & 3
- Step 1 miss → Step 2 tried; Step 2 hit short-circuits Step 3
- All three miss → result.found is False
- Cache hit returns directly without calling steps
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biorxiv_finder.cache import FileCache
from biorxiv_finder.models import ArticleMeta, StepResult
from biorxiv_finder import pipeline


def make_article(pmid="12345", doi="10.1038/test"):
    return ArticleMeta(
        pmid=pmid,
        doi=doi,
        title="Test article",
        abstract="Some abstract.",
    )


def fake_step_found(step_name, biorxiv_doi="10.1101/2023.01.01.123456", server="biorxiv"):
    return MagicMock(return_value=StepResult(
        step_name=step_name,
        tried=True,
        found=True,
        biorxiv_doi=biorxiv_doi,
        server=server,
        raw={"mocked": True},
    ))


def fake_step_miss(step_name):
    return MagicMock(return_value=StepResult(
        step_name=step_name, tried=True, found=False, raw={"mocked": True},
    ))


def test_step1_hit_short_circuits():
    art = make_article()
    with patch.object(pipeline, "query_biorxiv_pubs", fake_step_found("biorxiv_pubs")), \
         patch.object(pipeline, "query_crossref", fake_step_miss("crossref")) as m_cr, \
         patch.object(pipeline, "query_europe_pmc", fake_step_miss("europepmc")) as m_ep:
        r = pipeline.find_biorxiv_for_article(art, cache=None, enable_embedding=False)
    assert r.found
    assert r.matched_via == "biorxiv_pubs"
    assert r.biorxiv_doi == "10.1101/2023.01.01.123456"
    assert not m_cr.called, "Step 2 should NOT be called when Step 1 hits"
    assert not m_ep.called, "Step 3 should NOT be called when Step 1 hits"
    print("OK -- test_step1_hit_short_circuits")


def test_step2_hit_short_circuits_step3():
    art = make_article()
    with patch.object(pipeline, "query_biorxiv_pubs", fake_step_miss("biorxiv_pubs")), \
         patch.object(pipeline, "query_crossref", fake_step_found("crossref", biorxiv_doi="10.1101/x.y.z")), \
         patch.object(pipeline, "query_europe_pmc", fake_step_miss("europepmc")) as m_ep:
        r = pipeline.find_biorxiv_for_article(art, cache=None, enable_embedding=False)
    assert r.found
    assert r.matched_via == "crossref"
    assert r.biorxiv_doi == "10.1101/x.y.z"
    assert not m_ep.called, "Step 3 should NOT be called when Step 2 hits"
    print("OK -- test_step2_hit_short_circuits_step3")


def test_step3_hit():
    art = make_article()
    with patch.object(pipeline, "query_biorxiv_pubs", fake_step_miss("biorxiv_pubs")), \
         patch.object(pipeline, "query_crossref", fake_step_miss("crossref")), \
         patch.object(pipeline, "query_europe_pmc", fake_step_found("europepmc", biorxiv_doi="10.1101/aaa")):
        r = pipeline.find_biorxiv_for_article(art, cache=None, enable_embedding=False)
    assert r.found
    assert r.matched_via == "europepmc"
    assert r.biorxiv_doi == "10.1101/aaa"
    print("OK -- test_step3_hit")


def test_all_miss():
    art = make_article()
    with patch.object(pipeline, "query_biorxiv_pubs", fake_step_miss("biorxiv_pubs")), \
         patch.object(pipeline, "query_crossref", fake_step_miss("crossref")), \
         patch.object(pipeline, "query_europe_pmc", fake_step_miss("europepmc")):
        r = pipeline.find_biorxiv_for_article(art, cache=None, enable_embedding=False)
    assert not r.found
    assert r.matched_via is None
    assert r.biorxiv_doi is None
    # All three steps should have been tried & recorded
    assert "biorxiv_pubs" in r.details
    assert "crossref" in r.details
    assert "europepmc" in r.details
    print("OK -- test_all_miss")


def test_cache_short_circuit():
    art = make_article(pmid="99999", doi="10.1234/cache-test")
    with tempfile.TemporaryDirectory() as tmp:
        cache = FileCache(tmp)
        # First call: real step (mocked to hit on Step 1)
        with patch.object(pipeline, "query_biorxiv_pubs",
                          fake_step_found("biorxiv_pubs", biorxiv_doi="10.1101/cached")), \
             patch.object(pipeline, "query_crossref", fake_step_miss("crossref")), \
             patch.object(pipeline, "query_europe_pmc", fake_step_miss("europepmc")):
            r1 = pipeline.find_biorxiv_for_article(art, cache=cache)
        assert r1.found and r1.biorxiv_doi == "10.1101/cached"

        # Second call: every step is patched to RAISE — should be served from cache
        def boom(*a, **kw):
            raise RuntimeError("should not be called; cache should have served")
        with patch.object(pipeline, "query_biorxiv_pubs", boom), \
             patch.object(pipeline, "query_crossref", boom), \
             patch.object(pipeline, "query_europe_pmc", boom):
            r2 = pipeline.find_biorxiv_for_article(art, cache=cache)
        assert r2.found
        assert r2.biorxiv_doi == "10.1101/cached"
        print("OK -- test_cache_short_circuit")


def test_no_doi_skips_step1_and_2():
    """If input has no DOI, Step 1 and Step 2 still 'try' but return error/not-found.
    Step 3 (which uses PMID, not DOI) is the only one with a real chance."""
    art = ArticleMeta(pmid="55555", doi=None, title="No DOI article")
    with patch.object(pipeline, "query_europe_pmc",
                      fake_step_found("europepmc", biorxiv_doi="10.1101/from_epmc")):
        # query_biorxiv_pubs and query_crossref are NOT patched; they receive None DOI
        # and should return with `tried=False` or error, but not crash.
        r = pipeline.find_biorxiv_for_article(art, cache=None, enable_embedding=False)
    assert r.found
    assert r.matched_via == "europepmc"
    # Steps 1 and 2 should be recorded as tried=False or with error
    s1 = r.details["biorxiv_pubs"]
    s2 = r.details["crossref"]
    assert s1.get("found") is False
    assert s2.get("found") is False
    print("OK -- test_no_doi_skips_step1_and_2")


if __name__ == "__main__":
    test_step1_hit_short_circuits()
    test_step2_hit_short_circuits_step3()
    test_step3_hit()
    test_all_miss()
    test_cache_short_circuit()
    test_no_doi_skips_step1_and_2()
    print("\nAll pipeline tests passed.")
