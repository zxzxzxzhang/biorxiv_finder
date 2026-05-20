"""Five-step pipeline runner.

Given an ArticleMeta (Step 0 output), tries Steps 1 → 5 in order,
short-circuiting as soon as a preprint is found.
"""

from __future__ import annotations
import logging
import time
from pathlib import Path
from typing import Optional

from .cache import FileCache, TTL_FOUND, TTL_NOT_FOUND
from .models import ArticleMeta, MatchResult
from .embedding import get_embedder
from .step1_biorxiv_pubs import query_biorxiv_pubs
from .step2_crossref import query_crossref
from .step3_europepmc import query_europe_pmc
from .step4_title_match import query_title_match
from .step5_pmc_fulltext import query_pmc_fulltext
from .step6_local_index import query_local_index


logger = logging.getLogger(__name__)

# Fine-tuned bi-encoder (Plan B). Used by matcher modes B / AB; modes
# rules / A use stock SPECTER2.
_FT_MODEL = Path(__file__).resolve().parent.parent / "models" / "biencoder_ft"


def _embedder_for_mode(matcher_mode: str):
    """Return the article encoder for the matcher mode (None if deps missing)."""
    if matcher_mode in ("B", "AB"):
        if _FT_MODEL.exists():
            return get_embedder(model_name=str(_FT_MODEL), use_adapter=False)
        logger.warning("matcher_mode=%s: fine-tuned model not found at %s; "
                       "falling back to stock SPECTER2.", matcher_mode, _FT_MODEL)
    return get_embedder()


def find_biorxiv_for_article(
    article: ArticleMeta,
    cache: Optional[FileCache] = None,
    enable_title_match: bool = True,
    enable_pmc_fulltext: bool = True,
    local_index_db: Optional[str] = None,
    enable_embedding: bool = True,
    semantic_topk: int = 200,
    matcher_mode: str = "rules",
    check_published_doi: bool = True,
) -> MatchResult:
    """Run Steps 1 → 6 for one article. Short-circuit on first hit.

    Step ordering rationale (cheap → expensive, structured → fuzzy):
      1. bioRxiv /pubs/  — structured link via bioRxiv's own DB
      2. CrossRef relation — structured link via publisher metadata
      3. EuropePMC commentCorrectionList — structured link via aggregator
      4. EuropePMC title+author fuzzy search — fuzzy match via 3rd-party index
      5. PMC full text scan — author-declared preprint refs in body
      6. Local bioRxiv SQLite/FTS5 — direct full-coverage local lookup

    Step 6 is the "direct bioRxiv search" — runs only when local_index_db
    points to a SQLite DB built by tools/build_biorxiv_index.py.

    Steps 4 & 6 additionally score candidates on SPECTER2 abstract-embedding
    similarity (the article is encoded once, lazily, only if Steps 1-3 miss).

    Disable any step:
      enable_title_match=False     → skip Step 4
      enable_pmc_fulltext=False    → skip Step 5
      local_index_db=None          → skip Step 6
      enable_embedding=False       → Steps 4 & 6 use title-only scoring
    """
    t0 = time.time()
    result = MatchResult(
        pmid=article.pmid,
        input_doi=article.doi,
        input_title=article.title,
    )

    # v14: Step 4 / Step 6 now reject candidates whose preprint's published_doi
    # points to a different journal article (the ARF3 false-positive class)
    # via bioRxiv `/details.published` + CrossRef `relation.is-preprint-of`.
    # v13: Step 4 accepts non-bioRxiv preprint servers (Research Square, ...).
    # v12: --keep-step4 alongside --biorxiv-db.
    # v11: matcher mode (rules/A/B/AB) part of the key.
    cache_key = f"match:v14:{matcher_mode}:{article.pmid}"
    if cache:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit for PMID %s", article.pmid)
            return _from_cache(cached)

    # ---- Step 1: bioRxiv pubs ----
    s1 = query_biorxiv_pubs(article.doi)
    result.details["biorxiv_pubs"] = s1.to_dict()
    if s1.error:
        result.errors.append(f"step1: {s1.error}")
    if s1.found:
        result.found = True
        result.biorxiv_doi = s1.biorxiv_doi
        result.server = s1.server
        result.matched_via = "biorxiv_pubs"
        result.confidence = "high"
        result.elapsed_sec = round(time.time() - t0, 3)
        if cache:
            cache.set(cache_key, result.to_dict(), ttl_seconds=TTL_FOUND)
        return result

    # ---- Step 2: CrossRef relation ----
    s2 = query_crossref(article.doi, cache=cache)
    result.details["crossref"] = s2.to_dict()
    if s2.error:
        result.errors.append(f"step2: {s2.error}")
    if s2.found:
        result.found = True
        result.biorxiv_doi = s2.biorxiv_doi
        result.server = s2.server or "biorxiv"
        result.matched_via = "crossref"
        result.confidence = "high"
        result.elapsed_sec = round(time.time() - t0, 3)
        if cache:
            cache.set(cache_key, result.to_dict(), ttl_seconds=TTL_FOUND)
        return result

    # ---- Step 3: Europe PMC ----
    s3 = query_europe_pmc(article.pmid, cache=cache, input_doi=article.doi)
    result.details["europepmc"] = s3.to_dict()
    if s3.error:
        result.errors.append(f"step3: {s3.error}")
    if s3.found:
        result.found = True
        result.biorxiv_doi = s3.biorxiv_doi
        result.server = s3.server or "biorxiv"
        result.matched_via = "europepmc"
        result.confidence = "high"
        result.elapsed_sec = round(time.time() - t0, 3)
        if cache:
            cache.set(cache_key, result.to_dict(), ttl_seconds=TTL_FOUND)
        return result

    # ---- Article embedding (lazy: only reached when Steps 1-3 all miss) ----
    # Encode the article's title+abstract once; the vector is reused by Step 4
    # and Step 6. The encoder depends on the matcher mode (stock SPECTER2 for
    # rules/A, the fine-tuned bi-encoder for B/AB). None when embeddings are
    # disabled or the ML deps/model are unavailable — title-only fallback.
    article_embedding = None
    if enable_embedding and (enable_title_match or local_index_db):
        embedder = _embedder_for_mode(matcher_mode)
        if embedder is not None and (article.title or article.abstract):
            try:
                article_embedding = embedder.encode_one(
                    article.title, article.abstract,
                )
            except Exception as e:
                logger.warning(
                    "Embedding failed for PMID %s: %s; title-only scoring",
                    article.pmid, e,
                )

    # ---- Step 4: Title + author fuzzy matching (EuropePMC) ----
    if enable_title_match:
        s4 = query_title_match(article, cache=cache,
                               article_embedding=article_embedding,
                               check_published_doi=check_published_doi)
        result.details["title_match"] = s4.to_dict()
        if s4.error:
            result.errors.append(f"step4: {s4.error}")
        if s4.found:
            result.found = True
            result.biorxiv_doi = s4.biorxiv_doi
            result.server = s4.server or "biorxiv"
            result.matched_via = "title_match"
            result.confidence = "medium"
            result.elapsed_sec = round(time.time() - t0, 3)
            if cache:
                cache.set(cache_key, result.to_dict(), ttl_seconds=TTL_FOUND)
            return result

    # ---- Step 5: PMC full text scan ----
    if enable_pmc_fulltext and article.pmcid:
        s5 = query_pmc_fulltext(article, cache=cache)
        result.details["pmc_fulltext"] = s5.to_dict()
        if s5.error:
            result.errors.append(f"step5: {s5.error}")
        if s5.found:
            result.found = True
            result.biorxiv_doi = s5.biorxiv_doi
            result.server = s5.server or "biorxiv"
            result.matched_via = "pmc_fulltext"
            validation = (s5.raw or {}).get("validation", "")
            result.confidence = (
                "high" if validation == "reverse_published_field" else "medium"
            )
            result.elapsed_sec = round(time.time() - t0, 3)
            if cache:
                cache.set(cache_key, result.to_dict(), ttl_seconds=TTL_FOUND)
            return result

    # ---- Step 6: Local bioRxiv SQLite index (direct, no API) ----
    if local_index_db:
        s6 = query_local_index(article, db_path=local_index_db,
                               article_embedding=article_embedding,
                               semantic_topk=semantic_topk,
                               matcher_mode=matcher_mode,
                               check_published_doi=check_published_doi)
        result.details["local_index"] = s6.to_dict()
        if s6.error:
            result.errors.append(f"step6: {s6.error}")
        if s6.found:
            result.found = True
            result.biorxiv_doi = s6.biorxiv_doi
            result.server = s6.server or "biorxiv"
            result.matched_via = "local_index"
            # High confidence if reverse-validated by published_doi, or if
            # the H1 hard rule fired (verbatim abstract opening — conclusive).
            raw6 = s6.raw or {}
            score6 = raw6.get("score") or {}
            reverse = raw6.get("reverse_validated", False)
            h1 = (score6.get("h1_abstract_prefix", False)
                  or score6.get("decision_reason") == "abstract_prefix")
            result.confidence = "high" if (reverse or h1) else "medium"
            result.elapsed_sec = round(time.time() - t0, 3)
            if cache:
                cache.set(cache_key, result.to_dict(), ttl_seconds=TTL_FOUND)
            return result

    # Not found in any step
    result.elapsed_sec = round(time.time() - t0, 3)
    if cache:
        cache.set(cache_key, result.to_dict(), ttl_seconds=TTL_NOT_FOUND)
    return result


def _from_cache(d: dict) -> MatchResult:
    """Reconstruct MatchResult from cached dict."""
    return MatchResult(
        pmid=d.get("pmid", ""),
        input_doi=d.get("input_doi"),
        input_title=d.get("input_title", ""),
        found=d.get("found", False),
        biorxiv_doi=d.get("biorxiv_doi"),
        server=d.get("server"),
        matched_via=d.get("matched_via"),
        confidence=d.get("confidence", "n/a"),
        details=d.get("details", {}) or {},
        errors=d.get("errors", []) or [],
        elapsed_sec=d.get("elapsed_sec", 0.0),
    )
