"""Tests for Step 6 (local bioRxiv SQLite index search)."""
import sys
import sqlite3
import tempfile
import unicodedata
import re as re_mod
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder import step6_local_index as s6
from biorxiv_finder.models import ArticleMeta, Author


# Same normalization the real builder applies before inserting into FTS
_REMOVE_NO_SPACE = re_mod.compile(r"['\-]")
_NON_ALNUM = re_mod.compile(r"[^a-z0-9\s;]+")
_MULTI_WS = re_mod.compile(r"\s+")


def _norm_for_fts(s):
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = _REMOVE_NO_SPACE.sub("", s)
    s = _NON_ALNUM.sub(" ", s)
    s = _MULTI_WS.sub(" ", s).strip()
    return s


# ---------- Build a tiny test SQLite DB ----------

def _make_test_db(records):
    """Create a temporary SQLite DB with the same schema as the real index."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    conn.execute("""
        CREATE TABLE preprints (
            doi TEXT PRIMARY KEY,
            server TEXT,
            title TEXT,
            authors TEXT,
            abstract TEXT,
            date TEXT,
            category TEXT,
            published_doi TEXT,
            version INTEGER,
            embedding BLOB,
            inserted_at TEXT
        )
    """)
    conn.execute("""
        CREATE VIRTUAL TABLE preprints_fts USING fts5(
            doi UNINDEXED, title, authors, abstract,
            tokenize = "unicode61 remove_diacritics 2"
        )
    """)
    for r in records:
        conn.execute("""
            INSERT INTO preprints (doi, server, title, authors, abstract,
                                   date, category, published_doi, version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            r["doi"], r.get("server", "biorxiv"), r["title"], r["authors"],
            r.get("abstract", ""), r.get("date", "2024-01-01"),
            r.get("category", ""), r.get("published_doi", ""), r.get("version", 1),
        ))
        # NOTE: same normalization the real builder applies
        conn.execute("""
            INSERT INTO preprints_fts (doi, title, authors, abstract)
            VALUES (?, ?, ?, ?)
        """, (r["doi"], r["title"], _norm_for_fts(r["authors"]),
              r.get("abstract", "")))
    conn.commit()
    conn.close()
    s6.close_thread_conn()
    return tmp.name


def _art(pmid="1", doi="10.1038/x", title="A long enough title for matching",
         authors=None, year=2024):
    if authors is None:
        authors = [Author(last_name="Smith")]
    return ArticleMeta(
        pmid=pmid, doi=doi, title=title, year=year, authors=authors,
    )


# ---------- FTS query building ----------

def test_build_fts_query_first_and_last_author():
    art = _art(authors=[
        Author(last_name="Smith"), Author(last_name="Chen"),
        Author(last_name="Garcia"), Author(last_name="Jumper"),
    ])
    q = s6._build_fts_query(art)
    assert q is not None
    assert "authors:smith" in q.lower()
    assert "authors:jumper" in q.lower()
    assert " and " in q.lower()
    print("OK -- test_build_fts_query_first_and_last_author")


def test_build_fts_query_single_author():
    art = _art(authors=[Author(last_name="Einstein")])
    q = s6._build_fts_query(art)
    assert q is not None
    assert "authors:einstein" in q.lower()
    print("OK -- test_build_fts_query_single_author")


def test_build_fts_query_no_authors():
    art = _art(authors=[])
    assert s6._build_fts_query(art) is None
    print("OK -- test_build_fts_query_no_authors")


def test_build_title_fts_query_picks_distinctive_tokens():
    art = _art(title="Spatiotemporal chromatin accessibility during embryogenesis",
               authors=[])
    q = s6._build_title_fts_query(art)
    assert q is not None
    assert "title:" in q.lower()
    assert " and " in q.lower()
    print("OK -- test_build_title_fts_query_picks_distinctive_tokens")


def test_build_title_fts_query_too_generic_returns_none():
    # A title of only short/stopword tokens yields too few distinctive
    # tokens → None (caller then has nothing to search).
    art = _art(title="A new study of the cell", authors=[])
    assert s6._build_title_fts_query(art) is None
    print("OK -- test_build_title_fts_query_too_generic_returns_none")


def test_fts_escape_token_handles_dangerous_chars():
    # Forbidden tokens shouldn't break FTS5
    assert "*" not in s6._fts_escape_token("foo*bar")
    assert '"' not in s6._fts_escape_token('foo"bar')
    assert "(" not in s6._fts_escape_token("foo(bar)")
    print("OK -- test_fts_escape_token_handles_dangerous_chars")


# ---------- Local search end-to-end ----------

def test_search_finds_matching_preprint():
    db = _make_test_db([
        {"doi": "10.1101/2024.01.15.575889",
         "title": "Highly accurate protein structure prediction with AlphaFold",
         "authors": "Jumper J; Evans R; Pritzel A; Hassabis D",
         "date": "2024-01-15",
         "published_doi": "10.1038/s41586-024-12345-6"},
        {"doi": "10.1101/2024.06.01.111111",
         "title": "Some unrelated paper",
         "authors": "Smith J; Wang B",
         "date": "2024-06-01"},
    ])
    try:
        art = _art(
            doi="10.1038/s41586-024-12345-6",
            title="Highly accurate protein structure prediction with AlphaFold",
            authors=[Author(last_name="Jumper"), Author(last_name="Evans"),
                     Author(last_name="Hassabis")],
            year=2024,
        )
        r = s6.query_local_index(art, db_path=db)
        assert r.found
        assert r.biorxiv_doi == "10.1101/2024.01.15.575889"
        assert r.raw["reverse_validated"] is True
        assert r.raw["score"]["title_similarity"] >= 0.95
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_search_finds_matching_preprint")


def test_search_rejects_wrong_paper_by_same_authors():
    """Author group has another paper. We should match on title, not just author."""
    db = _make_test_db([
        {"doi": "10.1101/2024.06.01.aaa",
         "title": "Climate change and coral reefs",
         "authors": "Jumper J; Evans R",  # same group, totally different paper
         "date": "2024-06-01"},
    ])
    try:
        art = _art(
            title="Highly accurate protein structure prediction",
            authors=[Author(last_name="Jumper"), Author(last_name="Evans")],
        )
        r = s6.query_local_index(art, db_path=db)
        assert not r.found
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_search_rejects_wrong_paper_by_same_authors")


def test_search_picks_best_among_multiple():
    db = _make_test_db([
        # Wrong paper from same group
        {"doi": "10.1101/wrong-1",
         "title": "Some other thing entirely",
         "authors": "Smith J; Garcia M",
         "date": "2022-01-01"},
        # Right paper (close title)
        {"doi": "10.1101/correct",
         "title": "Single-cell atlas of the human aortic immune cells in atherosclerosis",
         "authors": "Smith J; Garcia M",
         "date": "2024-03-01"},
        # Another wrong one
        {"doi": "10.1101/wrong-2",
         "title": "yet another unrelated piece",
         "authors": "Smith J; Garcia M",
         "date": "2023-05-01"},
    ])
    try:
        art = _art(
            title="Single-cell atlas of human aortic immune cells in atherosclerosis",
            authors=[Author(last_name="Smith"), Author(last_name="Garcia")],
            year=2024,
        )
        r = s6.query_local_index(art, db_path=db)
        assert r.found, f"expected found, got raw={r.raw}"
        assert r.biorxiv_doi == "10.1101/correct"
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_search_picks_best_among_multiple")


def test_search_reverse_validation_via_published_doi():
    """If preprint.published_doi matches article.doi, mark reverse_validated=True."""
    db = _make_test_db([
        {"doi": "10.1101/aaa",
         "title": "A study of protein folding mechanisms",
         "authors": "Smith J; Jones K",
         "date": "2024-01-01",
         "published_doi": "10.1038/MY-PAPER"},
    ])
    try:
        art = _art(
            doi="10.1038/MY-PAPER",
            title="A study of protein folding mechanisms",
            authors=[Author(last_name="Smith"), Author(last_name="Jones")],
            year=2024,
        )
        r = s6.query_local_index(art, db_path=db)
        assert r.found
        assert r.raw["reverse_validated"] is True
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_search_reverse_validation_via_published_doi")


def test_search_no_reverse_when_published_doi_empty():
    """published_doi empty/NA -> still found but reverse_validated=False."""
    db = _make_test_db([
        {"doi": "10.1101/bbb",
         "title": "A study of protein folding mechanisms",
         "authors": "Smith J; Jones K",
         "date": "2024-01-01",
         "published_doi": ""},
    ])
    try:
        art = _art(
            doi="10.1038/MY-PAPER",
            title="A study of protein folding mechanisms",
            authors=[Author(last_name="Smith"), Author(last_name="Jones")],
            year=2024,
        )
        r = s6.query_local_index(art, db_path=db)
        assert r.found
        assert r.raw["reverse_validated"] is False
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_search_no_reverse_when_published_doi_empty")


def test_search_returns_no_results():
    db = _make_test_db([
        {"doi": "10.1101/zzz",
         "title": "Climate change",
         "authors": "Some Other; Random People",
         "date": "2024-01-01"},
    ])
    try:
        art = _art(
            authors=[Author(last_name="Jumper"), Author(last_name="Evans")],
        )
        r = s6.query_local_index(art, db_path=db)
        assert not r.found
        assert (r.raw or {}).get("n_candidates", 99) == 0
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_search_returns_no_results")


# ---------- Edge cases ----------

def test_no_db_path():
    art = _art()
    r = s6.query_local_index(art, db_path=None)
    assert r.error == "no_db_path"
    print("OK -- test_no_db_path")


def test_db_file_not_found():
    art = _art()
    r = s6.query_local_index(art, db_path="/nonexistent/path.db")
    assert r.error.startswith("db_not_found")
    print("OK -- test_db_file_not_found")


def test_insufficient_query():
    # Too-short title AND no article embedding -> nothing to search on.
    db = _make_test_db([])
    try:
        art = _art(title="Hi")  # too short
        r = s6.query_local_index(art, db_path=db)
        assert r.error == "insufficient_query"
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_insufficient_query")


def test_no_authors_falls_back_to_title_search():
    # An article with no parseable authors no longer errors out — Step 6
    # falls back to a distinctive-title-token FTS search.
    db = _make_test_db([
        {"doi": "10.1101/no-auth",
         "title": "Spatiotemporal chromatin accessibility during embryogenesis",
         "authors": "Smith J; Doe A",
         "abstract": "x", "date": "2024-01-01"},
    ])
    try:
        art = _art(
            title="Spatiotemporal chromatin accessibility during embryogenesis",
            authors=[],
        )
        r = s6.query_local_index(art, db_path=db)
        # No crash, no "no_authors" error; the title FTS path ran and
        # surfaced the candidate (acceptance still needs author/abstract
        # corroboration, which this minimal record lacks).
        assert r.error is None
        assert r.tried
        raw = r.raw or {}
        assert raw.get("n_candidates", 0) >= 1
        assert raw.get("by_source", {}).get("title", 0) >= 1
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_no_authors_falls_back_to_title_search")


def test_fts_query_with_punctuation_in_surname_doesnt_crash():
    """If a surname has weird chars after normalization, the FTS query should
    still be safe. (E.g. names like O'Brien get punctuation-stripped before
    we build the FTS query, but defense in depth matters.)"""
    db = _make_test_db([
        {"doi": "10.1101/o-brien",
         "title": "A long enough title for the test",
         "authors": "O'Brien J; Murphy S",
         "date": "2024-01-01"},
    ])
    try:
        art = _art(
            title="A long enough title for the test",
            authors=[Author(last_name="O'Brien"), Author(last_name="Murphy")],
        )
        r = s6.query_local_index(art, db_path=db)
        # Should find it without crashing
        assert r.found
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_fts_query_with_punctuation_in_surname_doesnt_crash")


# ---------- Pipeline integration ----------

def test_pipeline_step6_runs_when_others_miss_and_db_provided():
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    db = _make_test_db([
        {"doi": "10.1101/aaa",
         "title": "A long enough title for the test",
         "authors": "Smith J; Chen W",
         "date": "2024-01-01",
         "published_doi": "10.1038/x"},
    ])
    try:
        art = _art(
            doi="10.1038/x",
            title="A long enough title for the test",
            authors=[Author(last_name="Smith"), Author(last_name="Chen")],
            year=2024,
        )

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
             patch.object(pipeline, "query_pmc_fulltext",
                          return_value=StepResult(step_name="pmc_fulltext",
                                                  tried=True, found=False)):
            result = pipeline.find_biorxiv_for_article(
                art, cache=None, local_index_db=db, enable_embedding=False)

        assert result.found
        assert result.matched_via == "local_index"
        assert result.biorxiv_doi == "10.1101/aaa"
        assert result.confidence == "high"  # reverse-validated via published_doi
    finally:
        Path(db).unlink()
        s6.close_thread_conn()
    print("OK -- test_pipeline_step6_runs_when_others_miss_and_db_provided")


def test_pipeline_step6_skipped_when_no_db():
    """Without --biorxiv-db, Step 6 simply doesn't run."""
    from biorxiv_finder import pipeline
    from biorxiv_finder.models import StepResult

    art = _art(authors=[Author(last_name="Smith")])
    called = {"n": 0}

    def fake_s6(art, db_path=None, article_embedding=None, semantic_topk=200):
        called["n"] += 1
        return StepResult(step_name="local_index", tried=False)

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
         patch.object(pipeline, "query_pmc_fulltext",
                      return_value=StepResult(step_name="pmc_fulltext",
                                              tried=True, found=False)), \
         patch.object(pipeline, "query_local_index", side_effect=fake_s6):
        result = pipeline.find_biorxiv_for_article(
            art, cache=None, local_index_db=None, enable_embedding=False)

    assert called["n"] == 0
    assert not result.found
    print("OK -- test_pipeline_step6_skipped_when_no_db")


if __name__ == "__main__":
    test_build_fts_query_first_and_last_author()
    test_build_fts_query_single_author()
    test_build_fts_query_no_authors()
    test_build_title_fts_query_picks_distinctive_tokens()
    test_build_title_fts_query_too_generic_returns_none()
    test_fts_escape_token_handles_dangerous_chars()
    test_search_finds_matching_preprint()
    test_search_rejects_wrong_paper_by_same_authors()
    test_search_picks_best_among_multiple()
    test_search_reverse_validation_via_published_doi()
    test_search_no_reverse_when_published_doi_empty()
    test_search_returns_no_results()
    test_no_db_path()
    test_db_file_not_found()
    test_insufficient_query()
    test_no_authors_falls_back_to_title_search()
    test_fts_query_with_punctuation_in_surname_doesnt_crash()
    test_pipeline_step6_runs_when_others_miss_and_db_provided()
    test_pipeline_step6_skipped_when_no_db()
    print("\nAll Step 6 tests passed.")
