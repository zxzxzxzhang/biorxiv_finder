"""Step 6: Match preprint against a LOCAL SQLite copy of the bioRxiv/medRxiv corpus.

This replaces (or complements) Step 4 with a local FTS5 search instead of
EuropePMC's search API. Advantages:
  - 100% coverage of bioRxiv/medRxiv (no third-party indexing lag)
  - Sub-millisecond per-query latency
  - No API rate limits
  - Can also reverse-validate locally via the `published_doi` column

Prerequisite: build the index with tools/build_biorxiv_index.py first, then
embed it with tools/embed_index.py (for semantic retrieval).

Candidate generation and judgement are deliberately separated (cf.
PreprintMatch, Roberts et al. 2023): generation maximizes recall, judgement
enforces precision.

  1. CANDIDATE GENERATION — union of three sources, deduped by DOI:
       A. Semantic top-K: the article's SPECTER2 vector vs. EVERY preprint
          embedding in the index (see index_vectors.py). No author/title
          filter — this is the recall engine and works even when the author
          list changed completely.
       B. Author FTS5 query (first + last author surname).
       C. Title-token FTS5 query (distinctive title words) — cheap fallback.
  2. JUDGEMENT — each candidate goes through `scoring.decide_match`, plus
     two hard rules: H1 verbatim abstract opening, H2 exact pre-colon title.
  3. Pick the highest-ranked accepted candidate.
  4. If its `published_doi` matches our input DOI, escalate confidence
     (reverse-validation, no HTTP).

Confidence:
  - "high"   if reverse-validated via published_doi, or H1 (abstract_prefix)
  - "medium" if scoring passed but no reverse validation possible
"""
from __future__ import annotations
import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Optional, Dict, Any, List

from .models import StepResult, ArticleMeta
from .step4_title_match import (
    title_similarity,
    _surnames_from_article,
    _surnames_from_epmc_authorstring,
    author_overlap,
    is_author_overlap_sufficient,
    date_sane,
    _normalize_surname,
    _extract_title_tokens,
)
from .scoring import (
    decide_match, match_rank, abstract_prefix_match, title_colon_match,
)
from .embedding import from_blob, cosine
from .index_vectors import get_vector_index, DEFAULT_TOPK


logger = logging.getLogger(__name__)


# Per-FTS-query row cap (author / title searches).
FTS_LIMIT = 100
# Nearest neighbours pulled from the semantic index per article.
SEMANTIC_TOPK = DEFAULT_TOPK
# Overall cap on the merged candidate pool fed to the scorer. Scoring a
# candidate is microseconds (precomputed embeddings), so this is generous.
MAX_CANDIDATES = 300


# ----------------------------------------------------------------------
# Connection management: one SQLite handle per thread.
# SQLite connections aren't thread-safe by default; we use thread-local
# storage so each worker thread gets its own connection.
# ----------------------------------------------------------------------
_tls = threading.local()


def _get_conn(db_path: str) -> sqlite3.Connection:
    conn = getattr(_tls, "conn", None)
    if conn is not None and getattr(_tls, "db_path", None) == db_path:
        return conn
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _tls.conn = conn
    _tls.db_path = db_path
    return conn


def close_thread_conn() -> None:
    """Close this thread's local DB connection if any (for tests)."""
    conn = getattr(_tls, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass
    _tls.conn = None
    _tls.db_path = None


# ----------------------------------------------------------------------
# FTS5 query building
# ----------------------------------------------------------------------

# Strip characters that have special meaning in FTS5 MATCH syntax.
# Anything dangerous becomes a space.
_FTS_DANGEROUS = re.compile(r"[\"'(){}\[\]:*+\-^!<>?\\/]")


def _fts_escape_token(s: str) -> str:
    """Make `s` safe to embed inside an FTS5 MATCH expression."""
    s = _FTS_DANGEROUS.sub(" ", s)
    s = s.strip()
    return s


def _build_fts_query(article: ArticleMeta) -> Optional[str]:
    """Build an FTS5 MATCH expression for the authors column.

    Mirrors Step 4's anchoring strategy: AND together first + last author
    surnames (when distinct). Returns None if not enough info.

    Note: surnames are already lowercased and punctuation-stripped by
    `_normalize_surname` from Step 4, matching the form stored in FTS
    (which the builder normalizes with `normalize_for_fts`). So a name
    like "O'Brien" → "obrien" both at index and query time.
    """
    if not article.authors:
        return None

    surnames: List[str] = []

    first_last = (article.authors[0].last_name or "").strip()
    first_norm = _normalize_surname(first_last)
    if first_norm:
        surnames.append(first_norm)

    if len(article.authors) > 1:
        last_last = (article.authors[-1].last_name or "").strip()
        last_norm = _normalize_surname(last_last)
        if last_norm and last_norm != first_norm:
            surnames.append(last_norm)

    if not surnames:
        return None

    # Escape each surname (should already be punctuation-free after
    # _normalize_surname, but defense in depth).
    safe = [_fts_escape_token(s) for s in surnames if _fts_escape_token(s)]
    if not safe:
        return None

    # Restrict to the authors column. FTS5 syntax: `authors: token`.
    # Combine with AND.
    parts = [f"authors:{s}" for s in safe]
    return " AND ".join(parts)


# Distinctive title tokens AND-ed together for the title-search fallback.
# Only 2: ANDing more makes the query so strict that a reworded published
# title matches no preprint (a 5-token AND returned 0 rows for every miss in
# testing). 2 long technical terms keep it a usable recall net; the scorer
# then filters. `_extract_title_tokens` sorts by length desc, so these are
# the 2 most distinctive words.
_TITLE_FTS_MAX_TOKENS = 2
_TITLE_FTS_MIN_TOKENS = 2


def _build_title_fts_query(article: ArticleMeta) -> Optional[str]:
    """Build an FTS5 MATCH expression on the 2 most distinctive title tokens.

    A cheap recall net complementing the semantic and author searches.
    Reuses Step 4's `_extract_title_tokens` (drops stopwords / generic
    research filler, keeps the longest technical terms). Returns None when
    fewer than `_TITLE_FTS_MIN_TOKENS` distinctive tokens survive.
    """
    tokens = _extract_title_tokens(article.title or "", max_n=_TITLE_FTS_MAX_TOKENS)
    safe = [_fts_escape_token(t) for t in tokens]
    safe = [s for s in safe if s]
    if len(safe) < _TITLE_FTS_MIN_TOKENS:
        return None
    return " AND ".join(f"title:{s}" for s in safe)


# ----------------------------------------------------------------------
# Query the local index
# ----------------------------------------------------------------------

def _run_fts(conn: sqlite3.Connection, fts_query: str,
             limit: int) -> List[Dict[str, Any]]:
    """Execute one FTS5 MATCH query; return row dicts ([] on syntax error)."""
    try:
        cur = conn.execute("""
            SELECT p.doi, p.server, p.title, p.authors, p.abstract,
                   p.date, p.category, p.published_doi, p.embedding
            FROM preprints_fts
            JOIN preprints p ON p.doi = preprints_fts.doi
            WHERE preprints_fts MATCH ?
            LIMIT ?
        """, (fts_query, limit))
    except sqlite3.OperationalError as e:
        # FTS5 syntax error from a malformed query — log and return empty
        logger.warning("step6: FTS query failed (%s) for query=%r", e, fts_query)
        return []
    return [dict(row) for row in cur.fetchall()]


def _fetch_by_dois(conn: sqlite3.Connection,
                   dois: List[str]) -> List[Dict[str, Any]]:
    """Fetch full preprint records for a list of DOIs (used by semantic path)."""
    out: List[Dict[str, Any]] = []
    CHUNK = 400
    for i in range(0, len(dois), CHUNK):
        chunk = dois[i:i + CHUNK]
        placeholders = ",".join("?" * len(chunk))
        cur = conn.execute(f"""
            SELECT doi, server, title, authors, abstract,
                   date, category, published_doi, embedding
            FROM preprints WHERE doi IN ({placeholders})
        """, chunk)
        out.extend(dict(row) for row in cur.fetchall())
    return out


def collect_candidates(
    db_path: str,
    article: ArticleMeta,
    article_embedding=None,
    semantic_topk: int = SEMANTIC_TOPK,
) -> tuple:
    """Gather candidate preprints from up to three sources, deduped by DOI.

    Returns (rows, source_map):
      - rows:       list of preprint record dicts (capped at MAX_CANDIDATES)
      - source_map: {doi -> set of {"semantic", "author", "title"}}

    The semantic source (A) is what makes Step 6 robust to changed author
    lists; B/C are cheap precise/lexical complements. All sources are
    UNIONed — generation maximizes recall, the scorer enforces precision.
    """
    conn = _get_conn(db_path)
    rows_by_doi: Dict[str, Dict[str, Any]] = {}
    source_map: Dict[str, set] = {}

    def _record(rows, tag):
        for r in rows:
            doi = r["doi"]
            rows_by_doi.setdefault(doi, r)
            source_map.setdefault(doi, set()).add(tag)

    # A. Semantic top-K over the whole embedded corpus.
    if article_embedding is not None and semantic_topk > 0:
        vindex = get_vector_index(db_path)
        if vindex is not None:
            for doi, _cos in vindex.topk(article_embedding, semantic_topk):
                source_map.setdefault(doi, set()).add("semantic")

    # B. Author-anchored FTS.
    author_query = _build_fts_query(article)
    if author_query:
        _record(_run_fts(conn, author_query, FTS_LIMIT), "author")

    # C. Title-token FTS.
    title_query = _build_title_fts_query(article)
    if title_query:
        _record(_run_fts(conn, title_query, FTS_LIMIT), "title")

    # Fetch full records for semantic-only DOIs not already loaded by B/C.
    missing = [d for d in source_map if d not in rows_by_doi]
    if missing:
        for r in _fetch_by_dois(conn, missing):
            rows_by_doi.setdefault(r["doi"], r)

    rows = [rows_by_doi[d] for d in source_map if d in rows_by_doi]
    if len(rows) > MAX_CANDIDATES:
        # If we must truncate, keep semantically-retrieved candidates first —
        # they carry the strongest recall signal.
        rows.sort(key=lambda r: 0 if "semantic" in source_map.get(r["doi"], ())
                  else 1)
        rows = rows[:MAX_CANDIDATES]
    return rows, source_map


# ----------------------------------------------------------------------
# Per-candidate scoring (reuse Step 4's logic with local-record shape)
# ----------------------------------------------------------------------

def _score_local_candidate(
    article: ArticleMeta,
    rec: Dict[str, Any],
    article_embedding=None,
) -> Dict[str, Any]:
    """Score a local preprint record against the article.

    Combines lexical title similarity with SPECTER2 abstract similarity (when
    `article_embedding` is supplied and the candidate row has a stored
    embedding) and routes the accept/reject call through `decide_match` —
    a weak title can be rescued by a strong semantic abstract match.

    `date` is YYYY-MM-DD here, more precise than EuropePMC's pubYear.
    """
    ts = title_similarity(article.title, rec.get("title", ""))

    art_surnames = _surnames_from_article(article)
    cand_surnames = _surnames_from_epmc_authorstring(rec.get("authors", ""))
    overlap = author_overlap(art_surnames, cand_surnames)
    authors_ok = is_author_overlap_sufficient(
        overlap,
        article_n=len(art_surnames),
        cand_n=len(cand_surnames),
    )

    # Extract year from date 'YYYY-MM-DD'
    cand_year = None
    date_str = rec.get("date") or ""
    if len(date_str) >= 4 and date_str[:4].isdigit():
        cand_year = int(date_str[:4])

    d_ok = date_sane(article.year, cand_year)

    # Semantic abstract similarity — uses the embedding precomputed by
    # tools/embed_index.py and stored in the `embedding` BLOB column. None if
    # embeddings are disabled or this preprint hasn't been embedded yet.
    abstract_sim = None
    if article_embedding is not None:
        cand_emb = from_blob(rec.get("embedding"))
        if cand_emb is not None:
            abstract_sim = cosine(article_embedding, cand_emb)

    # Hard rules: H1 verbatim abstract opening, H2 exact pre-colon title.
    h1 = abstract_prefix_match(article.abstract, rec.get("abstract") or "")
    h2 = title_colon_match(article.title, rec.get("title") or "")

    decision = decide_match(ts, abstract_sim, authors_ok, d_ok,
                            author_overlap=overlap,
                            hard_title=h2, hard_abstract=h1)

    return {
        "title_similarity": round(ts, 3),
        "abstract_similarity": (round(abstract_sim, 3)
                                if abstract_sim is not None else None),
        "author_overlap": overlap,
        "article_surnames": len(art_surnames),
        "cand_surnames": len(cand_surnames),
        "authors_ok": authors_ok,
        "date_ok": d_ok,
        "h1_abstract_prefix": h1,
        "h2_title_colon": h2,
        "accepted": decision.accepted,
        "decision_reason": decision.reason,
        "cand_year": cand_year,
    }


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------

def query_local_index(
    article: ArticleMeta,
    db_path: Optional[str] = None,
    article_embedding=None,
    semantic_topk: int = SEMANTIC_TOPK,
) -> StepResult:
    """Step 6: find preprint via local SQLite (semantic + FTS) search.

    `article_embedding` is the article's SPECTER2 vector (title+abstract),
    computed once by the pipeline. When supplied it drives both the semantic
    candidate retrieval and per-candidate abstract scoring; when None, Step 6
    degrades to author/title FTS with title-only scoring.

    `semantic_topk` caps the global nearest-neighbour retrieval; 0 disables it.
    """
    res = StepResult(step_name="local_index")

    if not db_path:
        res.error = "no_db_path"
        return res
    if not Path(db_path).exists():
        res.error = f"db_not_found: {db_path}"
        return res
    # A usable query needs either a real title (for FTS) or an embedding
    # (for the semantic path). Without both, there is nothing to search on.
    has_title = bool(article.title) and len(article.title) >= 15
    if not has_title and article_embedding is None:
        res.error = "insufficient_query"
        return res

    res.tried = True

    # Candidate generation: semantic top-K ∪ author FTS ∪ title FTS.
    candidates, source_map = collect_candidates(
        db_path, article, article_embedding=article_embedding,
        semantic_topk=semantic_topk)

    def _src_counts() -> Dict[str, int]:
        c = {"semantic": 0, "author": 0, "title": 0}
        for srcs in source_map.values():
            for s in srcs:
                c[s] = c.get(s, 0) + 1
        return c

    if not candidates:
        res.raw = {"n_candidates": 0, "by_source": _src_counts(), "db": db_path}
        return res

    # Score every candidate; pick the highest-ranked accepted one.
    scored = []
    best_accepted = None
    best_score = None
    best_rank = -1.0
    input_doi_lower = (article.doi or "").lower().strip()

    for rec in candidates:
        s = _score_local_candidate(article, rec,
                                   article_embedding=article_embedding)
        scored.append({
            "doi": rec["doi"],
            "title": (rec.get("title") or "")[:100],
            "sources": sorted(source_map.get(rec["doi"], ())),
            "score": s,
        })
        if not s["accepted"]:
            continue
        rank = match_rank(s["title_similarity"], s["abstract_similarity"])
        if best_score is None or rank > best_rank:
            best_accepted = rec
            best_score = s
            best_rank = rank

    if best_accepted is None:
        # Keep the most title-similar rejects for diagnostics.
        scored.sort(key=lambda c: c["score"]["title_similarity"], reverse=True)
        res.raw = {
            "n_candidates": len(candidates),
            "by_source": _src_counts(),
            "all_scores": scored[:10],
            "all_rejected": True,
        }
        return res

    # Reverse-validate locally if possible: published_doi == input_doi
    published_doi = (best_accepted.get("published_doi") or "").strip().lower()
    reverse_validated = bool(
        input_doi_lower and published_doi
        and published_doi == input_doi_lower)

    res.found = True
    res.biorxiv_doi = best_accepted["doi"]
    res.server = best_accepted["server"]
    res.raw = {
        "n_candidates": len(candidates),
        "by_source": _src_counts(),
        "matched_record": {
            "doi": best_accepted["doi"],
            "title": best_accepted.get("title"),
            "authors": (best_accepted.get("authors") or "")[:200],
            "date": best_accepted.get("date"),
            "published_doi": published_doi or None,
        },
        "matched_sources": sorted(source_map.get(best_accepted["doi"], ())),
        "score": best_score,
        "reverse_validated": reverse_validated,
        "input_doi": input_doi_lower or None,
    }
    abs_sim = best_score["abstract_similarity"]
    logger.info(
        "step6: local-index found %s for pmid=%s "
        "(title_sim=%.2f, abstract_sim=%s, via=%s, author_overlap=%d, "
        "src=%s, reverse=%s)",
        best_accepted["doi"], article.pmid,
        best_score["title_similarity"],
        f"{abs_sim:.2f}" if abs_sim is not None else "n/a",
        best_score["decision_reason"],
        best_score["author_overlap"],
        "+".join(sorted(source_map.get(best_accepted["doi"], ()))) or "?",
        reverse_validated,
    )
    return res
