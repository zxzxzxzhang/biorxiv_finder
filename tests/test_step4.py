"""Tests for Step 4 (title + author fuzzy matching)."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder import step4_title_match as s4
from biorxiv_finder.models import ArticleMeta, Author


def _art(pmid="1", title="", doi=None, authors=None, year=2024):
    return ArticleMeta(
        pmid=pmid, title=title, doi=doi, year=year,
        authors=authors or [], abstract="",
    )


# ---------- Title normalization & similarity ----------

def test_title_normalization():
    n = s4._normalize_title
    assert n("Highly Accurate Protein Structure Prediction") == \
        "highly accurate protein structure prediction"
    assert n("Title with — punct!") == "title with punct"
    # Diacritics stripped
    assert n("Brönsted Acid Catalysis") == "bronsted acid catalysis"
    # Extra whitespace
    assert n("  multiple   spaces  ") == "multiple spaces"
    print("OK -- test_title_normalization")


def test_title_similarity_identical():
    assert s4.title_similarity("Protein folding study", "Protein folding study") == 1.0
    # Case + punctuation differences
    assert s4.title_similarity("Protein folding!", "protein folding") == 1.0
    print("OK -- test_title_similarity_identical")


def test_title_similarity_near_match():
    a = "Highly accurate protein structure prediction with AlphaFold"
    b = "Highly accurate protein structure prediction with AlphaFold."
    assert s4.title_similarity(a, b) >= 0.95
    print("OK -- test_title_similarity_near_match")


def test_title_similarity_word_reorder():
    a = "Protein structure prediction with deep learning"
    b = "Deep learning for protein structure prediction"
    # Token-reordering gets moderate (not high) similarity — that's by
    # design: heavily-reordered titles might actually be different papers.
    sim = s4.title_similarity(a, b)
    assert 0.5 <= sim < 0.85, \
        f"expected moderate sim (~0.7) for reorder, got {sim}"
    print("OK -- test_title_similarity_word_reorder")


def test_title_similarity_unrelated():
    a = "Single-cell RNA sequencing of mouse brain"
    b = "Climate change effects on coral reefs"
    sim = s4.title_similarity(a, b)
    assert sim < 0.3, f"unrelated titles should score low, got {sim}"
    print("OK -- test_title_similarity_unrelated")


# ---------- Author surname extraction ----------

def test_normalize_surname():
    assert s4._normalize_surname("Smith") == "smith"
    assert s4._normalize_surname("García") == "garcia"  # diacritics stripped
    assert s4._normalize_surname("O'Brien") == "obrien"
    # Particles are NOT dropped at the normalize level (they can be real
    # Vietnamese / Mandarin surnames). Multi-token particle stripping is
    # done in _surnames_from_epmc_authorstring instead.
    assert s4._normalize_surname("van") == "van"
    assert s4._normalize_surname("Le") == "le"  # Vietnamese surname
    print("OK -- test_normalize_surname")


def test_surnames_from_epmc_authorstring():
    # Typical EuropePMC format
    s = "Smith J; García M; Chen X-Y; van der Berg P"
    out = s4._surnames_from_epmc_authorstring(s)
    assert "smith" in out
    assert "garcia" in out
    assert "chen" in out
    # "van der Berg" — should pick "berg" (or "vanderberg" or similar)
    assert any("berg" in name for name in out), \
        f"expected 'berg' family name, got {out}"
    print("OK -- test_surnames_from_epmc_authorstring")


def test_surnames_from_epmc_preprint_format_uses_commas():
    # EuropePMC returns preprint authorStrings with COMMAS, not semicolons.
    # Real example from bioRxiv preprint 10.1101/2025.01.09.632262.
    # Without comma handling, every preprint candidate ends up with
    # cand_surnames=1 and author_overlap=0 → Step 4 silently rejects them
    # (this was the actual bug seen in results.jsonl).
    s = "Ganguly C, Martin L, Aribam S, Thomas LM, Rajan R."
    out = s4._surnames_from_epmc_authorstring(s)
    assert "ganguly" in out, out
    assert "martin" in out, out
    assert "aribam" in out, out
    assert "thomas" in out, out
    assert "rajan" in out, out
    print("OK -- test_surnames_from_epmc_preprint_format_uses_commas")


def test_surnames_from_epmc_preprint_with_diacritics_and_compound():
    # Preprint comma format combined with diacritics + compound surnames.
    s = "García M, van der Berg P, O'Brien J, Chen X-Y."
    out = s4._surnames_from_epmc_authorstring(s)
    assert "garcia" in out, out
    assert "obrien" in out, out
    assert "chen" in out, out
    assert any("berg" in name for name in out), out
    print("OK -- test_surnames_from_epmc_preprint_with_diacritics_and_compound")


def test_author_overlap_calculation():
    art_surnames = {"smith", "chen", "lopez", "garcia"}
    cand_surnames = {"smith", "chen", "kim"}
    overlap = s4.author_overlap(art_surnames, cand_surnames)
    assert overlap == 2  # smith, chen
    print("OK -- test_author_overlap_calculation")


def test_author_overlap_sufficiency():
    # 3 shared out of 4 (75%) → OK
    assert s4.is_author_overlap_sufficient(3, 4, 4)
    # 1 shared (below absolute floor) → not OK
    assert not s4.is_author_overlap_sufficient(1, 4, 4)
    # 2 shared out of 4 — only 50% of each list, below the pair fraction
    # (0.66) → REJECTED (coincidental common-surname pair).
    assert not s4.is_author_overlap_sufficient(2, 4, 4)
    # 2 shared but article roster is 6 → also rejected.
    assert not s4.is_author_overlap_sufficient(2, 6, 8)
    # 2 shared AND both papers have exactly 2 authors → fully matched → OK.
    assert s4.is_author_overlap_sufficient(2, 2, 2)
    # 2 shared, article has 2 authors / preprint has 3 (one added before
    # publication) → 100% and 67%, both >= 0.66 → OK (genuine small-team match).
    assert s4.is_author_overlap_sufficient(2, 2, 3)
    # 2 shared but preprint roster is 4 → 50% < 0.66 → rejected.
    assert not s4.is_author_overlap_sufficient(2, 2, 4)
    # 3 shared but only 33% of the smaller list → fraction gate rejects.
    assert not s4.is_author_overlap_sufficient(3, 9, 12)
    print("OK -- test_author_overlap_sufficiency")


# ---------- Date sanity ----------

def test_date_sane_preprint_before_pub():
    assert s4.date_sane(2024, 2023)  # preprint 1y before
    assert s4.date_sane(2024, 2021)  # preprint 3y before
    assert s4.date_sane(2025, 2021)  # 4y — was rejected by old 3-year window
    assert s4.date_sane(2024, 2018)  # preprint 6y before — at boundary
    assert s4.date_sane(2024, 2024)  # same year
    print("OK -- test_date_sane_preprint_before_pub")


def test_date_sane_rejects_old_preprint():
    # Now uses 6y window. Anything older than that is rejected.
    assert not s4.date_sane(2024, 2017)  # 7 years before — too old
    print("OK -- test_date_sane_rejects_old_preprint")


def test_date_sane_missing_info():
    # If either year is unknown, accept (don't reject)
    assert s4.date_sane(None, 2023)
    assert s4.date_sane(2024, None)
    assert s4.date_sane(None, None)
    print("OK -- test_date_sane_missing_info")


# ---------- Candidate scoring ----------

def test_score_candidate_accepts_good_match():
    article = _art(
        title="Highly accurate protein structure prediction with AlphaFold",
        authors=[Author(last_name="Jumper"), Author(last_name="Evans"),
                 Author(last_name="Pritzel"), Author(last_name="Hassabis")],
        year=2021,
    )
    cand = {
        "doi": "10.1101/2021.07.10.451804",
        "title": "Highly accurate protein structure prediction with AlphaFold",
        "authorString": "Jumper J; Evans R; Pritzel A; Hassabis D",
        "pubYear": "2021",
    }
    score = s4.score_candidate(article, cand)
    assert score["accepted"], f"expected accept, got {score}"
    assert score["title_similarity"] >= 0.92
    assert score["author_overlap"] >= 4
    print("OK -- test_score_candidate_accepts_good_match")


def test_score_candidate_rejects_different_paper():
    article = _art(
        title="Highly accurate protein structure prediction",
        authors=[Author(last_name="Jumper"), Author(last_name="Evans")],
        year=2021,
    )
    cand = {
        "doi": "10.1101/something.else",
        "title": "Climate change impact on coral reefs",
        "authorString": "Smith J; Chen W",  # entirely different
        "pubYear": "2020",
    }
    score = s4.score_candidate(article, cand)
    assert not score["accepted"]
    assert score["title_similarity"] < 0.5
    print("OK -- test_score_candidate_rejects_different_paper")


def test_score_candidate_rejects_title_match_but_no_author_overlap():
    """Strict: even if title matches perfectly, must also share authors."""
    article = _art(
        title="Protein folding mechanisms",
        authors=[Author(last_name="Smith"), Author(last_name="Jones")],
        year=2024,
    )
    cand = {
        "doi": "10.1101/x",
        "title": "Protein folding mechanisms",
        "authorString": "Garcia A; Wang B; Kim C",  # no overlap
        "pubYear": "2024",
    }
    score = s4.score_candidate(article, cand)
    assert not score["accepted"], f"should reject without author overlap, got {score}"
    print("OK -- test_score_candidate_rejects_title_match_but_no_author_overlap")


def test_score_candidate_rejects_author_match_but_different_title():
    """Strict: even if same authors, must also have matching title."""
    article = _art(
        title="Single-cell RNA-seq of immune cells",
        authors=[Author(last_name="Smith"), Author(last_name="Jones"),
                 Author(last_name="Chen")],
        year=2024,
    )
    cand = {
        "doi": "10.1101/x",
        "title": "CRISPR screening reveals novel cancer dependencies",  # unrelated
        "authorString": "Smith J; Jones K; Chen W",
        "pubYear": "2024",
    }
    score = s4.score_candidate(article, cand)
    assert not score["accepted"]
    print("OK -- test_score_candidate_rejects_author_match_but_different_title")


# ---------- query_title_match integration ----------

def test_query_title_match_no_title():
    r = s4.query_title_match(_art(title=""))
    assert not r.found
    assert r.error == "title_too_short"
    print("OK -- test_query_title_match_no_title")


def test_query_title_match_no_authors():
    r = s4.query_title_match(_art(title="A long enough title here"))
    assert not r.found
    assert r.error == "no_authors"
    print("OK -- test_query_title_match_no_authors")


def test_query_title_match_full_pipeline_hit():
    """Mock EuropePMC search + bioRxiv details, verify end-to-end."""
    article = _art(
        title="Highly accurate protein structure prediction with AlphaFold",
        authors=[Author(last_name="Jumper"), Author(last_name="Evans"),
                 Author(last_name="Pritzel"), Author(last_name="Hassabis")],
        year=2021,
    )
    epmc_response = {
        "resultList": {
            "result": [{
                "doi": "10.1101/2021.07.10.451804",
                "title": "Highly accurate protein structure prediction with AlphaFold",
                "authorString": "Jumper J; Evans R; Pritzel A; Hassabis D",
                "pubYear": "2021",
                "source": "PPR",
            }]
        }
    }
    fake_details = {"doi": "10.1101/2021.07.10.451804", "published": "10.1038/x"}

    with patch.object(s4, "http_get_json", return_value=epmc_response), \
         patch.object(s4, "fetch_details_any_server",
                      return_value=("biorxiv", fake_details)):
        r = s4.query_title_match(article, cache=None)

    assert r.found
    assert r.biorxiv_doi == "10.1101/2021.07.10.451804"
    assert r.server == "biorxiv"
    assert r.raw["score"]["title_similarity"] >= 0.92
    print("OK -- test_query_title_match_full_pipeline_hit")


def test_query_title_match_rejects_when_doi_doesnt_resolve():
    """Even if scoring passes, reject if DOI doesn't exist on bioRxiv."""
    article = _art(
        title="Highly accurate protein structure prediction with AlphaFold",
        authors=[Author(last_name="Jumper"), Author(last_name="Evans"),
                 Author(last_name="Pritzel"), Author(last_name="Hassabis")],
        year=2021,
    )
    epmc_response = {
        "resultList": {
            "result": [{
                "doi": "10.1101/fake-doi",
                "title": "Highly accurate protein structure prediction with AlphaFold",
                "authorString": "Jumper J; Evans R; Pritzel A; Hassabis D",
                "pubYear": "2021",
                "source": "PPR",
            }]
        }
    }
    with patch.object(s4, "http_get_json", return_value=epmc_response), \
         patch.object(s4, "fetch_details_any_server", return_value=None):
        r = s4.query_title_match(article, cache=None)
    assert not r.found
    print("OK -- test_query_title_match_rejects_when_doi_doesnt_resolve")


def test_query_title_match_accepts_research_square_with_no_prior_pub():
    """Multi-source Step 4: a Research Square preprint should be accepted
    when CrossRef has no `is-preprint-of` link (i.e. it's not yet published)."""
    article = _art(
        title="Highly accurate protein structure prediction with AlphaFold",
        authors=[Author(last_name="Jumper"), Author(last_name="Evans"),
                 Author(last_name="Pritzel"), Author(last_name="Hassabis")],
        year=2021,
    )
    epmc_response = {
        "resultList": {
            "result": [{
                "doi": "10.21203/rs.3.rs-12345",
                "title": "Highly accurate protein structure prediction with AlphaFold",
                "authorString": "Jumper J; Evans R; Pritzel A; Hassabis D",
                "pubYear": "2021",
                "source": "PPR",
            }]
        }
    }
    with patch.object(s4, "http_get_json", return_value=epmc_response), \
         patch.object(s4, "fetch_details_any_server") as mock_fetch, \
         patch.object(s4, "is_preprint_of", return_value=None):
        r = s4.query_title_match(article, cache=None)
    assert r.found, "Research Square preprint should be accepted"
    assert r.biorxiv_doi == "10.21203/rs.3.rs-12345"
    assert r.server == "research_square"
    # Non-bioRxiv DOI: must NOT hit the bioRxiv /details API
    assert mock_fetch.call_count == 0
    print("OK -- test_query_title_match_accepts_research_square_with_no_prior_pub")


def test_query_title_match_rejects_research_square_already_published_elsewhere():
    """ARF3-class FP: a Research Square preprint already published as a
    different journal article (CrossRef `is-preprint-of` points to some
    other DOI) must be rejected when the article being matched is NOT that
    other DOI."""
    article = _art(
        title="Highly accurate protein structure prediction with AlphaFold",
        doi="10.1038/s41586-021-DIFFERENT",          # article we're matching
        authors=[Author(last_name="Jumper"), Author(last_name="Evans"),
                 Author(last_name="Pritzel"), Author(last_name="Hassabis")],
        year=2024,
    )
    epmc_response = {
        "resultList": {
            "result": [{
                "doi": "10.21203/rs.3.rs-678090/v1",
                "title": "Highly accurate protein structure prediction with AlphaFold",
                "authorString": "Jumper J; Evans R; Pritzel A; Hassabis D",
                "pubYear": "2021",
                "source": "PPR",
            }]
        }
    }
    with patch.object(s4, "http_get_json", return_value=epmc_response), \
         patch.object(s4, "fetch_details_any_server") as mock_fetch, \
         patch.object(s4, "is_preprint_of",
                      return_value="10.1038/s41467-022-PRIOR"):
        r = s4.query_title_match(article, cache=None)
    assert not r.found, "Should reject preprint already published as different article"
    assert mock_fetch.call_count == 0
    print("OK -- test_query_title_match_rejects_research_square_already_published_elsewhere")


def test_query_title_match_rejects_biorxiv_already_published_elsewhere():
    """ARF3-class FP for bioRxiv: when the bioRxiv `/details.published` field
    points to a different journal article, reject the candidate."""
    article = _art(
        title="Highly accurate protein structure prediction with AlphaFold",
        doi="10.1038/s41586-2024-NEW",               # article we're matching
        authors=[Author(last_name="Jumper"), Author(last_name="Hassabis")],
        year=2024,
    )
    epmc_response = {
        "resultList": {
            "result": [{
                "doi": "10.1101/2021.07.10.451804",
                "title": "Highly accurate protein structure prediction with AlphaFold",
                "authorString": "Jumper J; Hassabis D",
                "pubYear": "2021",
                "source": "PPR",
            }]
        }
    }
    # bioRxiv /details says this preprint was published as a *different* article
    fake_details = ("biorxiv",
                    {"doi": "10.1101/2021.07.10.451804",
                     "published": "10.1038/s41586-021-OLD"})
    with patch.object(s4, "http_get_json", return_value=epmc_response), \
         patch.object(s4, "fetch_details_any_server", return_value=fake_details):
        r = s4.query_title_match(article, cache=None)
    assert not r.found, "Should reject bioRxiv preprint already published as different article"
    print("OK -- test_query_title_match_rejects_biorxiv_already_published_elsewhere")


def test_pipeline_step4_runs_when_others_miss():
    """End-to-end: when Steps 1-3 miss, Step 4 should run."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(
        title="A long enough title for step 4 to consider",
        doi="10.1038/x",
        authors=[Author(last_name="Smith"), Author(last_name="Jones"),
                 Author(last_name="Chen")],
        year=2024,
    )

    s4_called = {"n": 0}
    def fake_s4(art, cache=None, article_embedding=None, **kwargs):
        s4_called["n"] += 1
        return StepResult(step_name="title_match", tried=True, found=True,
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
         patch.object(pipeline, "query_title_match", side_effect=fake_s4):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_embedding=False)

    assert s4_called["n"] == 1
    assert result.found
    assert result.matched_via == "title_match"
    assert result.confidence == "medium"
    print("OK -- test_pipeline_step4_runs_when_others_miss")


def test_pipeline_step4_skipped_when_disabled():
    """With enable_title_match=False, Step 4 should not run."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(
        title="A long enough title",
        doi="10.1038/x",
        authors=[Author(last_name="Smith")],
        year=2024,
    )
    s4_called = {"n": 0}
    def fake_s4(art, cache=None, article_embedding=None, **kwargs):
        s4_called["n"] += 1
        return StepResult(step_name="title_match", tried=True, found=True,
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
         patch.object(pipeline, "query_title_match", side_effect=fake_s4):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_title_match=False)

    assert s4_called["n"] == 0
    assert not result.found
    print("OK -- test_pipeline_step4_skipped_when_disabled")


def test_pipeline_step4_short_circuits_earlier_hit():
    """If Step 1 hits, Step 4 should NOT run."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    article = _art(title="A long enough title", doi="10.1038/x",
                   authors=[Author(last_name="Smith")], year=2024)
    s4_called = {"n": 0}
    def fake_s4(art, cache=None, article_embedding=None, **kwargs):
        s4_called["n"] += 1
        return StepResult(step_name="title_match", tried=True, found=False)

    with patch.object(pipeline, "query_biorxiv_pubs",
                      return_value=StepResult(step_name="biorxiv_pubs",
                                              tried=True, found=True,
                                              biorxiv_doi="10.1101/x",
                                              server="biorxiv")), \
         patch.object(pipeline, "query_title_match", side_effect=fake_s4):
        result = pipeline.find_biorxiv_for_article(
            article, cache=None, enable_embedding=False)

    assert s4_called["n"] == 0
    assert result.found
    assert result.matched_via == "biorxiv_pubs"
    print("OK -- test_pipeline_step4_short_circuits_earlier_hit")


def test_step4_query_uses_first_and_last_author():
    """Query should anchor on both first and last author surnames."""
    article = _art(
        title="Some paper",
        authors=[
            Author(last_name="Smith"),
            Author(last_name="Chen"),
            Author(last_name="Garcia"),
            Author(last_name="Jumper"),  # last = PI
        ],
    )
    q = s4._build_search_query(article)
    assert q is not None
    q_lc = q.lower()
    assert 'auth:"smith"' in q_lc
    assert 'auth:"jumper"' in q_lc
    assert 'src:ppr' in q_lc
    # Should NOT include TITLE clauses — that was the bug we're fixing
    assert 'title' not in q_lc.replace('"', '')
    print("OK -- test_step4_query_uses_first_and_last_author")


def test_extract_title_tokens_picks_distinctive_words():
    """Title tokens used for narrowing should drop stopwords + short words."""
    title = "Spatiotemporal cellular map of the developing human reproductive tract"
    tokens = s4._extract_title_tokens(title, max_n=2)
    # "spatiotemporal" (14 chars) is most distinctive; "reproductive" (12) next.
    # "human", "the", "of", "map" are filtered (stopwords / too short).
    assert "spatiotemporal" in tokens, tokens
    # Top-2 should be the longest non-stopwords
    assert all(len(t) >= 6 for t in tokens), tokens
    print("OK -- test_extract_title_tokens_picks_distinctive_words")


def test_extract_title_tokens_returns_empty_for_generic_title():
    """All-stopword title yields no tokens; caller falls back to author-only."""
    title = "A new study of cell models and gene effects"
    tokens = s4._extract_title_tokens(title, max_n=2)
    # Every token here is a stopword or under 6 chars
    assert tokens == [], tokens
    print("OK -- test_extract_title_tokens_returns_empty_for_generic_title")


def test_extract_title_tokens_dedupes_and_sorts_by_length():
    title = "Cardiomyocyte cardiomyocyte therapy in pluripotent stem cells"
    tokens = s4._extract_title_tokens(title, max_n=3)
    assert "cardiomyocyte" in tokens
    # No duplicates
    assert len(set(tokens)) == len(tokens)
    # Sorted by length descending
    lengths = [len(t) for t in tokens]
    assert lengths == sorted(lengths, reverse=True), tokens
    print("OK -- test_extract_title_tokens_dedupes_and_sorts_by_length")


def test_step4_query_with_title_tokens_includes_TITLE_clause():
    """include_title_tokens=True should add TITLE:"word" clauses."""
    article = _art(
        title="Spatiotemporal cellular map of human reproductive tract",
        authors=[Author(last_name="Lorenzi"), Author(last_name="Vento-Tormo")],
    )
    q = s4._build_search_query(article, include_title_tokens=True)
    assert q is not None
    assert 'AUTH:"lorenzi"' in q.lower() or 'auth:"lorenzi"' in q.lower(), q
    assert 'title:' in q.lower(), f"narrowed query should include TITLE clause: {q}"
    assert 'src:ppr' in q.lower()
    print("OK -- test_step4_query_with_title_tokens_includes_TITLE_clause")


def test_step4_query_default_omits_title():
    """Backward compat: default _build_search_query omits TITLE."""
    article = _art(
        title="Some research topic about cardiomyocytes",
        authors=[Author(last_name="Smith"), Author(last_name="Chen")],
    )
    q = s4._build_search_query(article)
    assert q is not None
    assert "title:" not in q.lower(), q
    print("OK -- test_step4_query_default_omits_title")


def test_step4_falls_back_to_author_only_when_narrowed_returns_zero():
    """If narrowed query returns 0 candidates, fall back to author-only.
    Crucial for cases where title was reworded heavily between preprint and
    published version — no shared distinctive token survives.
    """
    article = _art(
        title="Spatiotemporal cellular map of the developing human reproductive tract",
        authors=[Author(last_name="Lorenzi"), Author(last_name="Vento-Tormo")],
        year=2025,
    )

    calls = []
    # First call (narrowed with TITLE:"spatiotemporal" ...): returns empty.
    # Second call (author-only): returns the real preprint with a different title.
    def fake_get(url, **kw):
        calls.append(url)
        if "TITLE" in url or "title%3a" in url.lower():
            return {"resultList": {"result": []}}
        return {"resultList": {"result": [{
            "doi": "10.1101/2021.05.05.442755",
            "title": "Mapping cells of the developing human reproductive tract",
            "authorString": "Lorenzi M, Vento-Tormo R, Roberts K.",
            "pubYear": "2021",
            "source": "PPR",
        }]}}

    with patch.object(s4, "http_get_json", side_effect=fake_get), \
         patch.object(s4, "fetch_details_any_server",
                      return_value=("biorxiv",
                                    {"doi": "10.1101/2021.05.05.442755",
                                     "published": "10.1038/x"})):
        r = s4.query_title_match(article, cache=None)

    assert r.found, f"Expected fallback to author-only to succeed: {r}"
    assert r.biorxiv_doi == "10.1101/2021.05.05.442755"
    # Should have tried BOTH queries
    assert len(calls) >= 2, calls
    print("OK -- test_step4_falls_back_to_author_only_when_narrowed_returns_zero")


def test_step4_paginates_via_cursormark():
    """If page 1 doesn't return the right preprint but more pages exist,
    follow the cursor. This catches the common-surname overflow case.
    """
    article = _art(
        title="Brain-wide analysis reveals movement encoding",
        authors=[Author(last_name="Wang"), Author(last_name="Druckmann")],
        year=2025,
    )

    page_responses = [
        {"resultList": {"result": [
            {"doi": "10.1101/wrong1", "title": "Some other paper by Wang and Druckmann",
             "authorString": "Wang H, Druckmann S.", "pubYear": "2023", "source": "PPR"},
        ]},
         "nextCursorMark": "PAGE2"},
        {"resultList": {"result": [
            {"doi": "10.1101/correct", "title": "Brain-wide analysis reveals movement encoding",
             "authorString": "Wang H, Druckmann S, Chen L.",
             "pubYear": "2024", "source": "PPR"},
        ]},
         "nextCursorMark": "PAGE2"},  # same cursor → terminates pagination
    ]
    page_iter = iter(page_responses)
    def fake_get(url, **kw):
        try: return next(page_iter)
        except StopIteration: return {"resultList": {"result": []}}

    with patch.object(s4, "http_get_json", side_effect=fake_get), \
         patch.object(s4, "fetch_details_any_server",
                      return_value=("biorxiv", {"doi": "10.1101/correct", "published": "10.1038/x"})):
        r = s4.query_title_match(article, cache=None)

    assert r.found, r
    assert r.biorxiv_doi == "10.1101/correct", \
        f"Should find the page-2 preprint, got {r.biorxiv_doi}"
    print("OK -- test_step4_paginates_via_cursormark")


def test_step4_query_single_author_works():
    """Single-author papers should still produce a valid query."""
    article = _art(
        title="Solo paper",
        authors=[Author(last_name="Einstein")],
    )
    q = s4._build_search_query(article)
    assert q is not None
    assert 'auth:"einstein"' in q.lower()
    print("OK -- test_step4_query_single_author_works")


def test_step4_picks_best_match_among_multiple_candidates():
    """When EuropePMC returns multiple preprints by the same author group,
    pick the one whose TITLE best matches (not just the first hit)."""
    article = _art(
        title="Single-cell atlas of human aortic immune cells in atherosclerosis",
        authors=[Author(last_name="Jumper"), Author(last_name="Evans"),
                 Author(last_name="Hassabis")],
        year=2024,
    )
    # Same author group's preprints: one matches, others don't
    epmc_response = {
        "resultList": {"result": [
            # Other paper from same group, unrelated topic
            {"doi": "10.1101/wrong-paper-1",
             "title": "Protein structure prediction with deep learning",
             "authorString": "Jumper J; Evans R; Hassabis D",
             "pubYear": "2021", "source": "PPR"},
            # The actual match (with minor title variation)
            {"doi": "10.1101/correct-paper",
             "title": "A single-cell atlas of the human aortic immune compartment in atherosclerosis",
             "authorString": "Jumper J; Evans R; Hassabis D",
             "pubYear": "2024", "source": "PPR"},
            # Another unrelated paper
            {"doi": "10.1101/wrong-paper-2",
             "title": "AlphaFold for proteomes",
             "authorString": "Jumper J; Evans R",
             "pubYear": "2022", "source": "PPR"},
        ]}
    }
    fake_details = {"doi": "10.1101/correct-paper", "published": "10.1038/x"}

    with patch.object(s4, "http_get_json", return_value=epmc_response), \
         patch.object(s4, "fetch_details_any_server",
                      return_value=("biorxiv", fake_details)):
        r = s4.query_title_match(article, cache=None)

    assert r.found
    # Should pick the matching paper, not the first one
    assert r.biorxiv_doi == "10.1101/correct-paper", \
        f"Should pick best title match, got {r.biorxiv_doi}"
    print("OK -- test_step4_picks_best_match_among_multiple_candidates")


def test_step4_rejects_all_when_no_candidate_title_matches():
    """If author group has many preprints but none match this paper's title,
    don't pick any (no false positive)."""
    article = _art(
        title="Single-cell RNA-seq of human pancreatic beta cells",
        authors=[Author(last_name="Smith"), Author(last_name="Chen")],
        year=2024,
    )
    epmc_response = {
        "resultList": {"result": [
            {"doi": "10.1101/p1",
             "title": "Climate change effects on coral reefs",
             "authorString": "Smith J; Chen W", "pubYear": "2023", "source": "PPR"},
            {"doi": "10.1101/p2",
             "title": "Earthquake prediction using machine learning",
             "authorString": "Smith J; Chen W", "pubYear": "2024", "source": "PPR"},
        ]}
    }
    with patch.object(s4, "http_get_json", return_value=epmc_response):
        r = s4.query_title_match(article, cache=None)

    assert not r.found
    assert r.raw.get("all_rejected") is True
    print("OK -- test_step4_rejects_all_when_no_candidate_title_matches")


def test_step4_threshold_075_accepts_minor_title_rewrite():
    """Calibration check: a typical preprint→published title rewrite should
    still cross the 0.75 threshold."""
    pub_title = "CRISPR-Cas13 mediated antiviral immunity in mammalian cells"
    pre_title = "Antiviral immunity by CRISPR-Cas13 in mammalian cells"  # reworded
    sim = s4.title_similarity(pub_title, pre_title)
    assert sim >= 0.75, f"Reworded title should pass 0.75 threshold, got {sim}"
    print("OK -- test_step4_threshold_075_accepts_minor_title_rewrite")


if __name__ == "__main__":
    test_title_normalization()
    test_title_similarity_identical()
    test_title_similarity_near_match()
    test_title_similarity_word_reorder()
    test_title_similarity_unrelated()
    test_normalize_surname()
    test_surnames_from_epmc_authorstring()
    test_surnames_from_epmc_preprint_format_uses_commas()
    test_surnames_from_epmc_preprint_with_diacritics_and_compound()
    test_author_overlap_calculation()
    test_author_overlap_sufficiency()
    test_date_sane_preprint_before_pub()
    test_date_sane_rejects_old_preprint()
    test_date_sane_missing_info()
    test_score_candidate_accepts_good_match()
    test_score_candidate_rejects_different_paper()
    test_score_candidate_rejects_title_match_but_no_author_overlap()
    test_score_candidate_rejects_author_match_but_different_title()
    test_query_title_match_no_title()
    test_query_title_match_no_authors()
    test_query_title_match_full_pipeline_hit()
    test_query_title_match_rejects_when_doi_doesnt_resolve()
    test_query_title_match_accepts_research_square_with_no_prior_pub()
    test_query_title_match_rejects_research_square_already_published_elsewhere()
    test_query_title_match_rejects_biorxiv_already_published_elsewhere()
    test_pipeline_step4_runs_when_others_miss()
    test_pipeline_step4_skipped_when_disabled()
    test_pipeline_step4_short_circuits_earlier_hit()
    test_step4_query_uses_first_and_last_author()
    test_extract_title_tokens_picks_distinctive_words()
    test_extract_title_tokens_returns_empty_for_generic_title()
    test_extract_title_tokens_dedupes_and_sorts_by_length()
    test_step4_query_with_title_tokens_includes_TITLE_clause()
    test_step4_query_default_omits_title()
    test_step4_falls_back_to_author_only_when_narrowed_returns_zero()
    test_step4_paginates_via_cursormark()
    test_step4_query_single_author_works()
    test_step4_picks_best_match_among_multiple_candidates()
    test_step4_rejects_all_when_no_candidate_title_matches()
    test_step4_threshold_075_accepts_minor_title_rewrite()
    print("\nAll Step 4 tests passed.")
