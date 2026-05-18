"""Step 5: Scan PMC full text for author-declared preprint references.

Inspired by GXL's approach of indexing PMC full text. Many recent CNS-tier
papers (Nature/Cell/Science) are required by funders to be open access in
PMC, AND many journals/funders now require authors to disclose preprint
versions of their work in the manuscript itself. Common disclosure patterns:

  - "An earlier version of this work was deposited on bioRxiv (doi: 10.1101/...)"
  - "Preprint posted at bioRxiv: 10.1101/..."
  - "This manuscript was previously posted on medRxiv (...)"

These disclosures are an INDEPENDENT signal from anything Steps 1-4 use:
they live in the paper's full text body, written by the authors themselves.
They're high-precision (authors don't accidentally mention a preprint that
isn't theirs) and high-recall (mandated by many recent OA policies).

We only run Step 5 when:
  - Steps 1-4 all missed
  - Article has a PMCID (meaning full text is in PMC OA)

We use EuropePMC's fullTextXML endpoint (free, no auth required):
  https://www.ebi.ac.uk/europepmc/webservices/rest/{PMCID}/fullTextXML

This is the same endpoint GXL uses to build their PMC corpus.
"""

from __future__ import annotations
import logging
import re
from typing import Optional, List, Dict, Any, Set
from urllib.parse import quote

from .http_utils import http_get_text, HttpError
from .models import StepResult, ArticleMeta
from .server_detection import (
    fetch_details_any_server,
    is_biorxiv_or_medrxiv_doi,
)
from .step4_title_match import title_similarity
from .cache import FileCache, TTL_FOUND, TTL_NOT_FOUND


logger = logging.getLogger(__name__)

_EPMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

# bioRxiv/medRxiv DOI patterns. The DOI scheme bioRxiv has used since 2013
# is "10.1101/YYYY.MM.DD.NNNNNN" (or variants). medRxiv newer DOIs use
# "10.64898/..." (post-2025 transition).
#
# We're permissive in extraction but strict in validation — any candidate
# DOI is checked against the bioRxiv/medRxiv API for actual existence.
_PREPRINT_DOI_PATTERNS = [
    # 10.1101/2024.01.15.575889  or  10.1101/123456
    re.compile(r"\b10\.1101/[A-Za-z0-9./-]+", re.IGNORECASE),
    # medRxiv newer prefix
    re.compile(r"\b10\.64898/[A-Za-z0-9./-]+", re.IGNORECASE),
]

# When a DOI is found, strip these trailing chars (they likely aren't part of it)
_DOI_TRAILING_JUNK = re.compile(r"[\.,;:\)\]\}\"\'\s>]+$")

# Hard cap on candidate DOIs to validate. PMC papers may cite dozens of
# preprints unrelated to this work; we don't want to spam the bioRxiv API.
MAX_CANDIDATES = 25


# -- Author-declaration context cues ---------------------------------
# Tightens the fallback path: without these signals near the DOI, a 10.1101/*
# mention is almost always a tool/method citation (Kilosort, STARsolo, scanpy,
# pyVIPER, etc.), NOT the author's own preprint. Empirically we observed
# ~90% false positives on the fallback path because of this.
#
# We require BOTH:
#   - a "declaration verb" phrase (deposited / posted / earlier version / ...)
#   - an "ownership cue" (this work / our manuscript / the present study / ...)
# within ±_CONTEXT_WINDOW chars of the DOI match.
_DECLARATION_PHRASES = (
    "deposit",                # "deposited on bioRxiv", "deposition", "deposit"
    "posted",                 # "previously posted", "first posted"
    "preprint version",
    "preprint of this",
    "preprint of our",
    "preprint of the",
    "earlier version",
    "previous version",
    "previously appeared",
    "previously available",
    "made available",
    "released as",
    "first appeared",
    "first released",
    "first uploaded",
    "submitted as",
    "available as a preprint",
    "available as preprint",
)

_OWNERSHIP_CUES = (
    "this work", "this manuscript", "this study", "this paper",
    "this article", "this research",
    "our work", "our manuscript", "our study", "our paper",
    "our article", "our research", "our findings",
    "the present", "the current",
)

# Distance (chars) from the DOI within which we look for context cues.
# 300 covers ~50 words on either side — typically the surrounding sentence or two.
_CONTEXT_WINDOW = 300

# Minimum title similarity between the preprint and the published paper for the
# fallback path. Set low because preprint↔published title rewrites can be heavy,
# but high enough to reject tool citations like Kilosort (sim≈0.34 in our data).
# Calibrated against observed correct hits which had sim 0.55-0.87.
TITLE_SIM_FALLBACK_MIN = 0.40


def _has_author_declaration_context(text: str, doi_start: int, doi_end: int) -> bool:
    """Return True if the DOI's surrounding text looks like an author-disclosure.

    Accepts under EITHER of:
      (1) JATS <related-article> tag within ±_CONTEXT_WINDOW. This is the
          structured publisher-curated way to declare the preprint-to-published
          link, and it's high precision. PMC JATS XML uses
            <related-article related-article-type="preprint" ...>
              <pub-id pub-id-type="doi">10.1101/...</pub-id>
            </related-article>
          to mark preprints, so detecting "related-article" near the DOI is
          essentially as good as parsing the XML.
      (2) Natural-language disclosure: BOTH a declaration verb AND an
          ownership cue. Either signal alone is too noisy:
          - "deposited" alone matches "data were deposited" methods boilerplate
          - "this work" alone matches casual back-references throughout the body
    """
    lo = max(0, doi_start - _CONTEXT_WINDOW)
    hi = min(len(text), doi_end + _CONTEXT_WINDOW)
    ctx = text[lo:hi].lower()
    # Signal (1): JATS structured preprint link
    if "related-article" in ctx:
        return True
    # Signal (2): natural-language disclosure
    has_verb = any(p in ctx for p in _DECLARATION_PHRASES)
    has_ownership = any(c in ctx for c in _OWNERSHIP_CUES)
    return has_verb and has_ownership


def _clean_doi(s: str) -> str:
    """Strip URL prefixes, trailing punctuation, leading whitespace."""
    s = s.strip()
    # Remove common URL prefixes (case-insensitive, with optional trailing space)
    for prefix in (
        "https://doi.org/", "http://doi.org/", "doi.org/",
        "https://dx.doi.org/", "http://dx.doi.org/", "dx.doi.org/",
        "doi:", "DOI:",
    ):
        if s.lower().startswith(prefix.lower()):
            s = s[len(prefix):].lstrip()
            break
    # Strip trailing punctuation
    s = _DOI_TRAILING_JUNK.sub("", s)
    return s.lower()


def extract_preprint_dois_from_text(text: str) -> List[Dict[str, Any]]:
    """Find all bioRxiv/medRxiv-looking DOIs in a body of text, with context flag.

    Returns a list of dicts {"doi": str, "author_declared": bool}. The
    `author_declared` flag captures whether the DOI's surrounding text
    looks like an author-disclosure ("this work was deposited on bioRxiv...")
    vs. an incidental method/tool citation ("we used Kilosort, 10.1101/...").

    DOIs are normalized (lowercased, trailing punctuation stripped),
    deduplicated, and preserve order of first occurrence.
    """
    if not text:
        return []
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for pat in _PREPRINT_DOI_PATTERNS:
        for match in pat.finditer(text):
            doi = _clean_doi(match.group(0))
            if not doi or doi in seen:
                continue
            # Sanity check: doi should still look like a DOI after cleaning
            if not is_biorxiv_or_medrxiv_doi(doi):
                continue
            seen.add(doi)
            out.append({
                "doi": doi,
                "author_declared": _has_author_declaration_context(
                    text, match.start(), match.end(),
                ),
            })
            if len(out) >= MAX_CANDIDATES:
                return out
    return out


def fetch_pmc_full_text(
    pmcid: str,
    cache: Optional[FileCache] = None,
) -> Optional[str]:
    """Fetch PMC full text JATS XML from EuropePMC.

    Returns the raw XML string, or None if not available (paper not in OA,
    PMC ID doesn't exist, fetch failed, etc.).
    """
    if not pmcid:
        return None
    pmcid = pmcid.strip()
    if not pmcid.upper().startswith("PMC"):
        pmcid = f"PMC{pmcid}"

    cache_key = f"pmc_fulltext:v1:{pmcid}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            # Empty string is a real negative result (paper not in OA)
            return cached if cached else None

    url = _EPMC_FULLTEXT.format(pmcid=quote(pmcid))
    try:
        # The endpoint returns XML, not JSON.
        # http_get_text returns None for 404 (accept_404=True default),
        # so we don't need to inspect the exception.
        xml_text = http_get_text(url, timeout=60, max_retries=2)
    except HttpError as e:
        # Non-404 errors after retries (5xx persistent, network failures)
        # — don't cache; let next run retry.
        logger.warning("step5: fullTextXML fetch failed for %s: %s", pmcid, e)
        return None

    if xml_text is None:
        # 404 — paper isn't in PMC OA. Cache the negative result.
        if cache is not None:
            cache.set(cache_key, "", ttl_seconds=TTL_NOT_FOUND)
        return None

    if not xml_text or len(xml_text) < 500:
        # Suspiciously small response — probably not a real full-text body.
        # Cache as negative.
        if cache is not None:
            cache.set(cache_key, "", ttl_seconds=TTL_NOT_FOUND)
        return None

    if cache is not None:
        # Full text is large; cache for a long time since it doesn't change
        cache.set(cache_key, xml_text, ttl_seconds=TTL_FOUND)
    return xml_text


def query_pmc_fulltext(
    article: ArticleMeta,
    cache: Optional[FileCache] = None,
) -> StepResult:
    """Step 5: extract author-declared preprint DOI from PMC full text."""
    res = StepResult(step_name="pmc_fulltext")

    if not article.pmcid:
        res.error = "no_pmcid"
        return res

    res.tried = True

    xml_text = fetch_pmc_full_text(article.pmcid, cache=cache)
    if not xml_text:
        res.raw = {"pmcid": article.pmcid, "full_text_available": False}
        return res

    # Find all candidate preprint DOIs (with author-declaration context flag)
    candidates_with_ctx = extract_preprint_dois_from_text(xml_text)
    if not candidates_with_ctx:
        res.raw = {
            "pmcid": article.pmcid,
            "full_text_available": True,
            "n_candidates": 0,
        }
        return res

    # For each candidate, validate:
    #   1. DOI exists on bioRxiv or medRxiv
    #   2. The preprint's `published` field (if set) matches our input DOI
    #      — this is the strong reverse-validation pattern from Step 3.
    #   3. If the preprint's `published` field is empty/NA, fall back to a
    #      MUCH stricter author-declaration check:
    #        a. The DOI must appear in author-disclosure context
    #           (`_has_author_declaration_context`), and
    #        b. The preprint's title must be similar enough to the published
    #           title (TITLE_SIM_FALLBACK_MIN). This is what rejects tool
    #           citations like Kilosort/STARsolo/scanpy that pass (a) by chance.
    #
    # Without (3a)+(3b), the fallback path is ~90% false positives because
    # tool/method preprint citations are extremely common in CNS-tier papers.
    input_doi_lower = (article.doi or "").lower().strip()

    validated_by_reverse: Optional[Dict[str, Any]] = None
    accepted_unverified: Optional[Dict[str, Any]] = None
    rejected: List[Dict[str, Any]] = []

    candidate_dois_only = [c["doi"] for c in candidates_with_ctx]

    for cand in candidates_with_ctx:
        doi = cand["doi"]
        author_declared = cand["author_declared"]
        hit = fetch_details_any_server(doi, cache=cache)
        if hit is None:
            rejected.append({"doi": doi, "reason": "not_on_biorxiv_or_medrxiv"})
            continue
        server, details = hit
        # Check the published field. bioRxiv uses "NA" or "" for unset.
        published_doi = (details.get("published") or "").strip().lower()
        if published_doi.upper() in ("", "NA", "N/A"):
            published_doi = ""

        cand_info = {
            "doi": doi,
            "server": server,
            "published_field": published_doi or None,
            "author_declared": author_declared,
        }

        if input_doi_lower and published_doi:
            if published_doi == input_doi_lower:
                # Perfect reverse-validation — strongest signal, always trust.
                validated_by_reverse = cand_info
                break
            else:
                rejected.append({
                    **cand_info,
                    "reason": "published_field_mismatch",
                    "input_doi": input_doi_lower,
                })
                continue

        # Fallback path: no reverse-validation possible. Apply strict checks.
        if not author_declared:
            rejected.append({**cand_info, "reason": "no_author_declaration_context"})
            continue
        pre_title = (details.get("title") or "").strip()
        ts = title_similarity(article.title, pre_title)
        cand_info["title_similarity"] = round(ts, 3)
        cand_info["preprint_title"] = pre_title[:120]
        if ts < TITLE_SIM_FALLBACK_MIN:
            rejected.append({
                **cand_info,
                "reason": "fallback_title_sim_too_low",
                "threshold": TITLE_SIM_FALLBACK_MIN,
            })
            continue
        # Both checks passed — accept as fallback candidate.
        # Prefer the FIRST passing candidate (earlier in document =
        # more likely to be the front-matter "this is our preprint" disclosure).
        if accepted_unverified is None:
            accepted_unverified = cand_info

    chosen: Optional[Dict[str, Any]] = validated_by_reverse or accepted_unverified

    if chosen is None:
        res.raw = {
            "pmcid": article.pmcid,
            "full_text_available": True,
            "n_candidates": len(candidates_with_ctx),
            "all_candidates": candidate_dois_only,
            "rejected": rejected[:10],
        }
        return res

    res.found = True
    res.biorxiv_doi = chosen["doi"]
    res.server = chosen["server"]
    res.raw = {
        "pmcid": article.pmcid,
        "matched_doi": chosen["doi"],
        "validation": "reverse_published_field" if validated_by_reverse
                       else "author_declared_in_fulltext",
        "candidate_dois": candidate_dois_only,
        "n_candidates": len(candidates_with_ctx),
        "n_rejected": len(rejected),
    }
    logger.info(
        "step5: PMC full text scan found %s for pmid=%s (pmcid=%s, validation=%s)",
        chosen["doi"], article.pmid, article.pmcid, res.raw["validation"],
    )
    return res
