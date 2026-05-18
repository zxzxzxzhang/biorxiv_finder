"""Tests for Step 5 (PMC full text scan)."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder import step5_pmc_fulltext as s5
from biorxiv_finder.models import ArticleMeta, Author


def _art(pmid="1", pmcid="PMC12345", doi="10.1038/x", title="A paper", authors=None):
    return ArticleMeta(
        pmid=pmid, pmcid=pmcid, doi=doi, title=title,
        authors=authors or [Author(last_name="Smith")], year=2024,
    )


# ---------- DOI cleanup helpers ----------

def test_clean_doi_strips_url_prefixes():
    assert s5._clean_doi("https://doi.org/10.1101/2024.01.15.575889") == \
        "10.1101/2024.01.15.575889"
    assert s5._clean_doi("doi:10.1101/abc") == "10.1101/abc"
    assert s5._clean_doi("DOI: 10.1101/abc") == "10.1101/abc"
    print("OK -- test_clean_doi_strips_url_prefixes")


def test_clean_doi_strips_trailing_punctuation():
    assert s5._clean_doi("10.1101/2024.01.15.575889.") == "10.1101/2024.01.15.575889"
    assert s5._clean_doi("10.1101/abc).") == "10.1101/abc"
    assert s5._clean_doi("10.1101/abc;") == "10.1101/abc"
    assert s5._clean_doi("10.1101/abc>") == "10.1101/abc"
    print("OK -- test_clean_doi_strips_trailing_punctuation")


# ---------- DOI extraction from full text ----------

def _dois_of(results):
    """Helper: extract just the DOI strings from extractor result dicts."""
    return [r["doi"] for r in results]


def test_extract_finds_biorxiv_doi_basic():
    text = "An earlier version of this work was deposited on bioRxiv (doi: 10.1101/2024.01.15.575889)."
    out = s5.extract_preprint_dois_from_text(text)
    assert _dois_of(out) == ["10.1101/2024.01.15.575889"]
    # This phrase has both "earlier version" + "this work" + "deposited" → declared
    assert out[0]["author_declared"] is True
    print("OK -- test_extract_finds_biorxiv_doi_basic")


def test_extract_finds_doi_in_jats_xml():
    xml = """<?xml version="1.0"?>
    <article>
      <body>
        <sec><title>Data availability</title>
        <p>This manuscript was previously posted as a preprint
        (https://doi.org/10.1101/2024.05.10.593123).</p>
        </sec>
      </body>
    </article>"""
    out = s5.extract_preprint_dois_from_text(xml)
    assert "10.1101/2024.05.10.593123" in _dois_of(out)
    print("OK -- test_extract_finds_doi_in_jats_xml")


def test_extract_deduplicates():
    text = """
    Preprint at bioRxiv: 10.1101/abc123.
    Earlier version: 10.1101/abc123 was deposited.
    """
    out = s5.extract_preprint_dois_from_text(text)
    assert _dois_of(out) == ["10.1101/abc123"]
    print("OK -- test_extract_deduplicates")


def test_extract_finds_multiple_unique_dois():
    """Papers can cite multiple preprints (e.g., related works)."""
    text = """
    Our previous work (10.1101/aaa.111) and the
    related study (10.1101/bbb.222) showed similar effects.
    """
    out = s5.extract_preprint_dois_from_text(text)
    dois = _dois_of(out)
    assert len(dois) == 2
    assert "10.1101/aaa.111" in dois
    assert "10.1101/bbb.222" in dois
    print("OK -- test_extract_finds_multiple_unique_dois")


def test_extract_handles_medrxiv_doi():
    text = "Preprint posted on medRxiv (doi: 10.64898/2025.01.20.12345)."
    out = s5.extract_preprint_dois_from_text(text)
    assert "10.64898/2025.01.20.12345" in _dois_of(out)
    print("OK -- test_extract_handles_medrxiv_doi")


def test_extract_ignores_non_preprint_dois():
    text = """
    Published in Nature: 10.1038/s41586-024-12345-6
    Cell paper: 10.1016/j.cell.2024.05.001
    Preprint: 10.1101/2024.01.15.575889
    """
    out = s5.extract_preprint_dois_from_text(text)
    # Should only find the bioRxiv one
    assert _dois_of(out) == ["10.1101/2024.01.15.575889"]
    print("OK -- test_extract_ignores_non_preprint_dois")


def test_extract_empty_text():
    assert s5.extract_preprint_dois_from_text("") == []
    assert s5.extract_preprint_dois_from_text(None) == []
    print("OK -- test_extract_empty_text")


def test_extract_caps_at_max_candidates():
    """Don't return unlimited DOIs even if the paper cites many."""
    text = " ".join(f"10.1101/paper.{i}" for i in range(100))
    out = s5.extract_preprint_dois_from_text(text)
    assert len(out) <= s5.MAX_CANDIDATES
    print("OK -- test_extract_caps_at_max_candidates")


# ---------- Author-declaration context check ----------

def test_context_check_accepts_typical_disclosure():
    """The canonical "earlier version deposited on bioRxiv" pattern."""
    text = "An earlier version of this work was deposited on bioRxiv (doi: 10.1101/X)."
    # Find DOI position
    start = text.index("10.1101/X")
    end = start + len("10.1101/X")
    assert s5._has_author_declaration_context(text, start, end) is True
    print("OK -- test_context_check_accepts_typical_disclosure")


def test_context_check_rejects_bare_tool_citation():
    """Methods-section tool citation should NOT pass."""
    # Realistic: tool name + a-la-cite pattern, NO 'this work' / 'our manuscript' / 'posted'
    text = "Spike sorting was performed using Kilosort (Pachitariu et al., 10.1101/061481), " \
           "followed by manual curation."
    start = text.index("10.1101/061481")
    end = start + len("10.1101/061481")
    assert s5._has_author_declaration_context(text, start, end) is False
    print("OK -- test_context_check_rejects_bare_tool_citation")


def test_context_check_rejects_declaration_verb_without_ownership():
    """'Data were deposited' is generic; without ownership cue, reject."""
    text = "Sequencing data were deposited in GEO; see also 10.1101/123 for the related dataset analysis tool."
    start = text.index("10.1101/123")
    end = start + len("10.1101/123")
    assert s5._has_author_declaration_context(text, start, end) is False
    print("OK -- test_context_check_rejects_declaration_verb_without_ownership")


def test_context_check_rejects_ownership_without_declaration_verb():
    """'This work' + DOI but no preprint-declaration verb → reject."""
    text = "This work cites 10.1101/abc.123 as a closely related precedent."
    start = text.index("10.1101/abc.123")
    end = start + len("10.1101/abc.123")
    assert s5._has_author_declaration_context(text, start, end) is False
    print("OK -- test_context_check_rejects_ownership_without_declaration_verb")


def test_context_check_accepts_when_signals_within_window():
    """Both signals within ±_CONTEXT_WINDOW chars should pass."""
    # Put 200 chars of filler between the cue and the DOI to make sure the
    # window catches it.
    filler = "x " * 100  # 200 chars
    text = f"This manuscript {filler} was previously deposited as preprint 10.1101/Y."
    start = text.index("10.1101/Y")
    end = start + len("10.1101/Y")
    assert s5._has_author_declaration_context(text, start, end) is True
    print("OK -- test_context_check_accepts_when_signals_within_window")


def test_context_check_accepts_jats_related_article_tag():
    """JATS <related-article> with preprint DOI is the publisher-curated link.
    Accept even when no natural-language cues are present (the XML structure
    IS the declaration). Real example: PMC11741254 / 41605928.
    """
    text = ('<related-article related-article-type="preprint" '
            'xlink:href="pmc11741254"><article-title>helical transition of the '
            'bridge helix</article-title><pub-id pub-id-type="doi">'
            '10.1101/2025.01.09.632262</pub-id></related-article>')
    doi = "10.1101/2025.01.09.632262"
    start = text.index(doi)
    end = start + len(doi)
    assert s5._has_author_declaration_context(text, start, end) is True
    print("OK -- test_context_check_accepts_jats_related_article_tag")


def test_context_check_still_rejects_mixed_citation_ref():
    """A DOI inside <mixed-citation> (the reference list) should NOT pass.
    These are cited works, not preprint declarations.
    """
    text = ('<mixed-citation publication-type="journal">Gonzalez-Castillo et al. '
            'In-Scanner Thoughts. biorxivorg (2024). 10.1101/2024.06.05.596482'
            '</mixed-citation>')
    doi = "10.1101/2024.06.05.596482"
    start = text.index(doi)
    end = start + len(doi)
    assert s5._has_author_declaration_context(text, start, end) is False
    print("OK -- test_context_check_still_rejects_mixed_citation_ref")


# ---------- fetch_pmc_full_text ----------

def test_fetch_pmc_full_text_no_pmcid():
    assert s5.fetch_pmc_full_text("") is None
    assert s5.fetch_pmc_full_text(None) is None
    print("OK -- test_fetch_pmc_full_text_no_pmcid")


def test_fetch_pmc_full_text_normalizes_id():
    """Should auto-prefix 'PMC' if missing."""
    captured = {}
    def fake_get(url, **kw):
        captured["url"] = url
        return "<article>test " + "x" * 1000 + "</article>"
    with patch.object(s5, "http_get_text", side_effect=fake_get):
        s5.fetch_pmc_full_text("12345")
    assert "PMC12345" in captured["url"]
    print("OK -- test_fetch_pmc_full_text_normalizes_id")


def test_fetch_pmc_full_text_handles_404():
    from biorxiv_finder.http_utils import HttpError
    def fake_get(url, **kw):
        raise HttpError("HTTP 404 on ...", status=404)
    with patch.object(s5, "http_get_text", side_effect=fake_get):
        result = s5.fetch_pmc_full_text("PMC99999")
    assert result is None
    print("OK -- test_fetch_pmc_full_text_handles_404")


def test_fetch_pmc_full_text_rejects_tiny_response():
    """Suspicious tiny response (< 500 chars) treated as not found."""
    with patch.object(s5, "http_get_text", return_value="<empty/>"):
        result = s5.fetch_pmc_full_text("PMC12345")
    assert result is None
    print("OK -- test_fetch_pmc_full_text_rejects_tiny_response")


# ---------- query_pmc_fulltext end-to-end ----------

def test_query_pmc_fulltext_no_pmcid():
    article = _art(pmcid=None)
    r = s5.query_pmc_fulltext(article)
    assert not r.found
    assert r.error == "no_pmcid"
    print("OK -- test_query_pmc_fulltext_no_pmcid")


def test_query_pmc_fulltext_no_full_text_available():
    """Article has PMCID but PMC has no full text (e.g., not in OA)."""
    article = _art(pmcid="PMC12345")
    with patch.object(s5, "fetch_pmc_full_text", return_value=None):
        r = s5.query_pmc_fulltext(article)
    assert r.tried
    assert not r.found
    assert r.raw["full_text_available"] is False
    print("OK -- test_query_pmc_fulltext_no_full_text_available")


def test_query_pmc_fulltext_no_preprint_in_body():
    """PMC has full text but no preprint DOI in body."""
    article = _art(pmcid="PMC12345")
    body = "This paper discusses many things. " * 50
    with patch.object(s5, "fetch_pmc_full_text", return_value=body):
        r = s5.query_pmc_fulltext(article)
    assert r.tried
    assert not r.found
    assert r.raw["n_candidates"] == 0
    print("OK -- test_query_pmc_fulltext_no_preprint_in_body")


def test_query_pmc_fulltext_reverse_validated_match():
    """Author-declared DOI matches AND reverse validation passes."""
    article = _art(pmcid="PMC12345", doi="10.1038/s41586-024-12345-6")
    body = """
    <article><body>
    An earlier version of this work was deposited on bioRxiv
    (doi: 10.1101/2024.01.15.575889).
    </body></article>
    """
    # bioRxiv says preprint 10.1101/... was published as 10.1038/s41586-024-12345-6
    biorxiv_details = {
        "doi": "10.1101/2024.01.15.575889",
        "published": "10.1038/s41586-024-12345-6",
    }
    with patch.object(s5, "fetch_pmc_full_text", return_value=body), \
         patch.object(s5, "fetch_details_any_server",
                      return_value=("biorxiv", biorxiv_details)):
        r = s5.query_pmc_fulltext(article)

    assert r.found
    assert r.biorxiv_doi == "10.1101/2024.01.15.575889"
    assert r.server == "biorxiv"
    assert r.raw["validation"] == "reverse_published_field"
    print("OK -- test_query_pmc_fulltext_reverse_validated_match")


def test_query_pmc_fulltext_accepts_author_declared_no_published_field():
    """When preprint's `published` field is empty, fallback accepts ONLY if
    (a) author-declaration context cues are present near the DOI AND
    (b) the preprint's title plausibly matches the published paper.
    """
    article = _art(pmcid="PMC12345", doi="10.1038/s41586-024-12345-6",
                   title="Mechanisms of synaptic plasticity in cortical circuits")
    # Body has BOTH a declaration verb ("posted") AND ownership cue ("this work").
    body = ("An earlier version of this work was posted on bioRxiv "
            "(10.1101/2024.06.20.999).</p>" + "x" * 1000)
    # bioRxiv has this preprint but no published field set yet; title overlaps
    # heavily with the published paper.
    biorxiv_details = {
        "doi": "10.1101/2024.06.20.999",
        "published": "NA",
        "title": "Mechanisms of synaptic plasticity in cortical circuits",
    }
    with patch.object(s5, "fetch_pmc_full_text", return_value=body), \
         patch.object(s5, "fetch_details_any_server",
                      return_value=("biorxiv", biorxiv_details)):
        r = s5.query_pmc_fulltext(article)

    assert r.found
    assert r.biorxiv_doi == "10.1101/2024.06.20.999"
    assert r.raw["validation"] == "author_declared_in_fulltext"
    print("OK -- test_query_pmc_fulltext_accepts_author_declared_no_published_field")


def test_query_pmc_fulltext_rejects_tool_citation_in_fallback():
    """The regression case: a tool/method preprint cited in Methods must NOT
    pass the fallback path. Real example: Kilosort 10.1101/061481 cited in a
    completely unrelated paper about brain-wide movement encoding.
    """
    article = _art(
        pmcid="PMC12345",
        doi="10.1038/s41593-MY-PAPER",
        title="Brain-wide analysis reveals movement encoding structured across brain areas",
    )
    body = ("Spike sorting was performed using Kilosort (Pachitariu et al., "
            "10.1101/061481) followed by manual curation in Phy.</p>" + "x" * 1000)
    biorxiv_details = {
        "doi": "10.1101/061481",
        "published": "NA",
        "title": "Kilosort: realtime spike-sorting for extracellular electrophysiology",
    }
    with patch.object(s5, "fetch_pmc_full_text", return_value=body), \
         patch.object(s5, "fetch_details_any_server",
                      return_value=("biorxiv", biorxiv_details)):
        r = s5.query_pmc_fulltext(article)

    assert not r.found
    rejected_str = str(r.raw.get("rejected", []))
    assert "no_author_declaration_context" in rejected_str, rejected_str
    print("OK -- test_query_pmc_fulltext_rejects_tool_citation_in_fallback")


def test_query_pmc_fulltext_rejects_fallback_when_title_diverges():
    """Even with proper author-declaration context, the fallback rejects
    when the preprint's title is too dissimilar from the published paper.
    Guards against context cues matching by chance in unrelated DOI mentions.
    """
    article = _art(
        pmcid="PMC12345",
        doi="10.1038/MY-PAPER",
        title="Spatiotemporal cellular map of the developing human reproductive tract",
    )
    body = ("This manuscript was previously deposited on bioRxiv: 10.1101/abc.999."
            "</p>" + "x" * 1000)
    biorxiv_details = {
        "doi": "10.1101/abc.999",
        "published": "NA",
        "title": "Kynurenic acid promotes activity-dependent synaptic pruning",  # unrelated
    }
    with patch.object(s5, "fetch_pmc_full_text", return_value=body), \
         patch.object(s5, "fetch_details_any_server",
                      return_value=("biorxiv", biorxiv_details)):
        r = s5.query_pmc_fulltext(article)

    assert not r.found
    rejected_str = str(r.raw.get("rejected", []))
    assert "fallback_title_sim_too_low" in rejected_str, rejected_str
    print("OK -- test_query_pmc_fulltext_rejects_fallback_when_title_diverges")


def test_query_pmc_fulltext_rejects_wrong_published_field():
    """DOI in PMC body but bioRxiv says it was published as a different paper.
    This catches cases where the paper cites someone ELSE's preprint."""
    article = _art(pmcid="PMC12345", doi="10.1038/MY-PAPER")
    body = "We thank the authors of (10.1101/some.unrelated.preprint) for...</p>" + "x" * 1000
    biorxiv_details = {
        "doi": "10.1101/some.unrelated.preprint",
        "published": "10.1038/THEIR-PAPER",  # published as a different paper!
    }
    with patch.object(s5, "fetch_pmc_full_text", return_value=body), \
         patch.object(s5, "fetch_details_any_server",
                      return_value=("biorxiv", biorxiv_details)):
        r = s5.query_pmc_fulltext(article)

    assert not r.found
    assert "published_field_mismatch" in str(r.raw.get("rejected", []))
    print("OK -- test_query_pmc_fulltext_rejects_wrong_published_field")


def test_query_pmc_fulltext_prefers_reverse_validated_over_unverified():
    """If multiple candidates, the reverse-validated one wins."""
    article = _art(pmcid="PMC12345", doi="10.1038/MY-PAPER")
    body = """
    See related preprint: 10.1101/other.preprint (no published field set)
    Our own: 10.1101/our.preprint
    """ + "x" * 1000

    def fake_fetch_details(doi, cache=None):
        if doi == "10.1101/other.preprint":
            return ("biorxiv", {"doi": doi, "published": "NA"})
        if doi == "10.1101/our.preprint":
            return ("biorxiv", {"doi": doi, "published": "10.1038/MY-PAPER"})
        return None

    with patch.object(s5, "fetch_pmc_full_text", return_value=body), \
         patch.object(s5, "fetch_details_any_server", side_effect=fake_fetch_details):
        r = s5.query_pmc_fulltext(article)

    assert r.found
    # Should pick the reverse-validated one, not the first author-declared
    assert r.biorxiv_doi == "10.1101/our.preprint"
    assert r.raw["validation"] == "reverse_published_field"
    print("OK -- test_query_pmc_fulltext_prefers_reverse_validated_over_unverified")


def test_query_pmc_fulltext_skips_dois_not_on_biorxiv():
    """If extracted DOI doesn't exist on bioRxiv/medRxiv, skip it."""
    article = _art(pmcid="PMC12345")
    body = "Mentioning 10.1101/fake.doi for some reason.</p>" + "x" * 1000
    with patch.object(s5, "fetch_pmc_full_text", return_value=body), \
         patch.object(s5, "fetch_details_any_server", return_value=None):
        r = s5.query_pmc_fulltext(article)

    assert not r.found
    rejected_str = str(r.raw.get("rejected", []))
    assert "not_on_biorxiv_or_medrxiv" in rejected_str
    print("OK -- test_query_pmc_fulltext_skips_dois_not_on_biorxiv")


# ---------- Pipeline integration ----------

def test_pipeline_step5_runs_when_others_miss():
    """End-to-end: Steps 1-4 miss → Step 5 runs."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(pmid="1", pmcid="PMC12345", doi="10.1038/x",
                   title="A long enough title for s4",
                   authors=[Author(last_name="Smith"), Author(last_name="Chen")])

    s5_called = {"n": 0}
    def fake_s5(art, cache=None):
        s5_called["n"] += 1
        return StepResult(step_name="pmc_fulltext", tried=True, found=True,
                          biorxiv_doi="10.1101/x", server="biorxiv",
                          raw={"validation": "reverse_published_field"})

    with patch.object(pipeline, "query_biorxiv_pubs",
                      return_value=StepResult(step_name="biorxiv_pubs",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_crossref",
                      return_value=StepResult(step_name="crossref",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_europe_pmc",
                      return_value=StepResult(step_name="europepmc",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_title_match",
                      return_value=StepResult(step_name="title_match",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_pmc_fulltext", side_effect=fake_s5):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_embedding=False)

    assert s5_called["n"] == 1
    assert result.found
    assert result.matched_via == "pmc_fulltext"
    assert result.confidence == "high"  # reverse-validated
    print("OK -- test_pipeline_step5_runs_when_others_miss")


def test_pipeline_step5_skipped_when_no_pmcid():
    """No PMCID → Step 5 should not run."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(pmid="1", pmcid=None, doi="10.1038/x",
                   title="title", authors=[Author(last_name="Smith")])

    s5_called = {"n": 0}
    def fake_s5(art, cache=None):
        s5_called["n"] += 1
        return StepResult(step_name="pmc_fulltext", tried=True, found=False)

    with patch.object(pipeline, "query_biorxiv_pubs",
                      return_value=StepResult(step_name="biorxiv_pubs",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_crossref",
                      return_value=StepResult(step_name="crossref",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_europe_pmc",
                      return_value=StepResult(step_name="europepmc",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_title_match",
                      return_value=StepResult(step_name="title_match",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_pmc_fulltext", side_effect=fake_s5):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_embedding=False)

    assert s5_called["n"] == 0  # never called because pmcid is None
    assert not result.found
    print("OK -- test_pipeline_step5_skipped_when_no_pmcid")


def test_pipeline_step5_disabled():
    """--no-pmc-fulltext disables Step 5 entirely."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(pmid="1", pmcid="PMC12345", doi="10.1038/x",
                   title="title", authors=[Author(last_name="Smith")])

    s5_called = {"n": 0}
    def fake_s5(art, cache=None):
        s5_called["n"] += 1
        return StepResult(step_name="pmc_fulltext", tried=True, found=True,
                          biorxiv_doi="10.1101/x", server="biorxiv")

    with patch.object(pipeline, "query_biorxiv_pubs",
                      return_value=StepResult(step_name="biorxiv_pubs",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_crossref",
                      return_value=StepResult(step_name="crossref",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_europe_pmc",
                      return_value=StepResult(step_name="europepmc",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_title_match",
                      return_value=StepResult(step_name="title_match",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_pmc_fulltext", side_effect=fake_s5):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_pmc_fulltext=False, enable_embedding=False)

    assert s5_called["n"] == 0
    assert not result.found
    print("OK -- test_pipeline_step5_disabled")


def test_pipeline_step5_short_circuits_after_earlier_hit():
    """If Step 1 hits, Step 5 should NOT run."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(pmid="1", pmcid="PMC12345", doi="10.1038/x",
                   title="title", authors=[Author(last_name="Smith")])

    s5_called = {"n": 0}
    def fake_s5(art, cache=None):
        s5_called["n"] += 1
        return StepResult(step_name="pmc_fulltext", tried=True, found=False)

    with patch.object(pipeline, "query_biorxiv_pubs",
                      return_value=StepResult(step_name="biorxiv_pubs",
                                              tried=True, found=True,
                                              biorxiv_doi="10.1101/x",
                                              server="biorxiv")), \
         patch.object(pipeline, "query_pmc_fulltext", side_effect=fake_s5):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_embedding=False)

    assert s5_called["n"] == 0
    assert result.matched_via == "biorxiv_pubs"
    print("OK -- test_pipeline_step5_short_circuits_after_earlier_hit")


def test_pipeline_step5_confidence_medium_when_no_reverse_validation():
    """When Step 5 finds via author-declaration but can't reverse-validate
    (preprint's `published` field empty), confidence should be 'medium'."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(pmid="1", pmcid="PMC12345", doi="10.1038/x",
                   title="title", authors=[Author(last_name="Smith")])

    def fake_s5(art, cache=None):
        return StepResult(step_name="pmc_fulltext", tried=True, found=True,
                          biorxiv_doi="10.1101/x", server="biorxiv",
                          raw={"validation": "author_declared_in_fulltext"})

    with patch.object(pipeline, "query_biorxiv_pubs",
                      return_value=StepResult(step_name="biorxiv_pubs",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_crossref",
                      return_value=StepResult(step_name="crossref",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_europe_pmc",
                      return_value=StepResult(step_name="europepmc",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_title_match",
                      return_value=StepResult(step_name="title_match",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_pmc_fulltext", side_effect=fake_s5):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_embedding=False)

    assert result.found
    assert result.confidence == "medium"
    print("OK -- test_pipeline_step5_confidence_medium_when_no_reverse_validation")


if __name__ == "__main__":
    test_clean_doi_strips_url_prefixes()
    test_clean_doi_strips_trailing_punctuation()
    test_extract_finds_biorxiv_doi_basic()
    test_extract_finds_doi_in_jats_xml()
    test_extract_deduplicates()
    test_extract_finds_multiple_unique_dois()
    test_extract_handles_medrxiv_doi()
    test_extract_ignores_non_preprint_dois()
    test_extract_empty_text()
    test_extract_caps_at_max_candidates()
    test_context_check_accepts_typical_disclosure()
    test_context_check_rejects_bare_tool_citation()
    test_context_check_rejects_declaration_verb_without_ownership()
    test_context_check_rejects_ownership_without_declaration_verb()
    test_context_check_accepts_when_signals_within_window()
    test_context_check_accepts_jats_related_article_tag()
    test_context_check_still_rejects_mixed_citation_ref()
    test_fetch_pmc_full_text_no_pmcid()
    test_fetch_pmc_full_text_normalizes_id()
    test_fetch_pmc_full_text_handles_404()
    test_fetch_pmc_full_text_rejects_tiny_response()
    test_query_pmc_fulltext_no_pmcid()
    test_query_pmc_fulltext_no_full_text_available()
    test_query_pmc_fulltext_no_preprint_in_body()
    test_query_pmc_fulltext_reverse_validated_match()
    test_query_pmc_fulltext_accepts_author_declared_no_published_field()
    test_query_pmc_fulltext_rejects_tool_citation_in_fallback()
    test_query_pmc_fulltext_rejects_fallback_when_title_diverges()
    test_query_pmc_fulltext_rejects_wrong_published_field()
    test_query_pmc_fulltext_prefers_reverse_validated_over_unverified()
    test_query_pmc_fulltext_skips_dois_not_on_biorxiv()
    test_pipeline_step5_runs_when_others_miss()
    test_pipeline_step5_skipped_when_no_pmcid()
    test_pipeline_step5_disabled()
    test_pipeline_step5_short_circuits_after_earlier_hit()
    test_pipeline_step5_confidence_medium_when_no_reverse_validation()
    print("\nAll Step 5 tests passed.")
