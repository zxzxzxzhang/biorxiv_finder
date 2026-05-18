"""Step 3: Europe PMC reverse-link lookup.

Europe PMC aggregates preprint↔published links from multiple sources. We use
the *structured* commentCorrectionList field on the published article record
to find the linked preprint. We DO NOT use text search to find preprints, as
that approach is prone to false positives (e.g. returning popular preprints
that merely cite the input PMID).

Strategy:
  1. Fetch the published article record via `EXT_ID:{pmid} AND SRC:MED`.
  2. From its commentCorrectionList, collect items where type contains
     "preprint" (case-insensitive). For each item:
       - If `id` looks like a bioRxiv DOI (10.1101/*), use it directly.
       - Otherwise, if `id` looks like an EuropePMC preprint EXT_ID (PPR*)
         and source is "PPR", resolve EXT_ID → DOI via a second query.
       - Also harvest any DOI-shaped tokens from `reference` text.
  3. Verify each candidate DOI via bioRxiv/medRxiv `/details/...`. Drop any
     that don't resolve.
  4. (REVERSE VALIDATION) If we have the published article's DOI, check that
     the preprint's `published` field matches. If it doesn't, reject the
     candidate to avoid false positives.

This step deliberately has NO text-search fallback — better to miss than
return a wrong match. Step 1 (bioRxiv pubs) and Step 2 (CrossRef) cover the
common cases reliably; Step 3 is for the remaining cases where the link only
exists in EuropePMC's aggregated metadata.
"""

from __future__ import annotations
import logging
import re
from typing import Optional, Dict, Any, List
import urllib.parse

from .http_utils import http_get_json, HttpError
from .models import StepResult
from .server_detection import (
    is_biorxiv_or_medrxiv_doi,
    fetch_details_any_server,
)
from .cache import FileCache


logger = logging.getLogger(__name__)

_EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# EuropePMC preprint EXT_IDs look like "PPR123456"
_PPR_EXTID_RE = re.compile(r"^PPR\d+$")
# Any DOI inside free text (we filter for bioRxiv prefix afterwards)
_DOI_TOKEN_RE = re.compile(r"10\.\d{4,9}/[^\s,;()<>\"']+", re.IGNORECASE)


def _normalize_doi(s: str) -> str:
    """Lowercase and strip — for case-insensitive DOI comparison."""
    return (s or "").strip().lower()


def _dois_match(a: str, b: str) -> bool:
    """Case-insensitive DOI equality."""
    return bool(a) and bool(b) and _normalize_doi(a) == _normalize_doi(b)


def _extract_preprint_candidates(article: Dict[str, Any]) -> List[Dict[str, str]]:
    """Pull preprint candidates from a published-article record's commentCorrectionList.

    Returns a list of dicts: {"doi": str | "", "ext_id": str | "", "type": str}.
    Each dict has at least one of `doi`/`ext_id` set. Order preserved.
    """
    out: List[Dict[str, str]] = []
    ccl = article.get("commentCorrectionList") or {}
    items = ccl.get("commentCorrection") or []
    if not isinstance(items, list):
        return out

    for item in items:
        if not isinstance(item, dict):
            continue
        cc_type = (item.get("type") or "").strip()
        if "preprint" not in cc_type.lower():
            continue

        cand: Dict[str, str] = {"doi": "", "ext_id": "", "type": cc_type}

        # 1) `id` may be a DOI, a numeric PMID, or an EuropePMC EXT_ID
        raw_id = (item.get("id") or "").strip()
        source = (item.get("source") or "").strip().upper()
        if is_biorxiv_or_medrxiv_doi(raw_id):
            cand["doi"] = raw_id
        elif _PPR_EXTID_RE.match(raw_id) or (source == "PPR" and raw_id):
            # PPR-source IDs need to be resolved to DOI later
            cand["ext_id"] = raw_id

        # 2) Some records also have a structured `doi` field
        maybe_doi = (item.get("doi") or "").strip()
        if not cand["doi"] and is_biorxiv_or_medrxiv_doi(maybe_doi):
            cand["doi"] = maybe_doi

        # 3) Scan `reference` text for embedded DOIs
        if not cand["doi"]:
            ref = item.get("reference") or ""
            for m in _DOI_TOKEN_RE.findall(ref):
                token = m.rstrip(".,;)")
                if is_biorxiv_or_medrxiv_doi(token):
                    cand["doi"] = token
                    break

        if cand["doi"] or cand["ext_id"]:
            out.append(cand)
            logger.debug("step3: preprint candidate from comments: %s", cand)

    return out


def _resolve_extid_to_doi(ext_id: str) -> Optional[str]:
    """Resolve a EuropePMC preprint EXT_ID (e.g. 'PPR123456') to its DOI.

    Returns the DOI if found and if it's a bioRxiv/medRxiv DOI; otherwise None.
    """
    if not ext_id:
        return None
    query = f"EXT_ID:{ext_id} AND SRC:PPR"
    url = (
        f"{_EPMC_SEARCH}?query={urllib.parse.quote(query)}"
        f"&resultType=lite&format=json&pageSize=1"
    )
    try:
        data = http_get_json(url, timeout=30, max_retries=2)
    except HttpError as e:
        logger.warning("step3: resolve EXT_ID %s failed: %s", ext_id, e)
        return None
    results = ((data or {}).get("resultList") or {}).get("result") or []
    if not results:
        return None
    doi = (results[0].get("doi") or "").strip()
    if is_biorxiv_or_medrxiv_doi(doi):
        logger.debug("step3: EXT_ID %s → DOI %s", ext_id, doi)
        return doi
    return None


def _validate_candidate(
    preprint_doi: str,
    input_doi: Optional[str],
    cache: Optional[FileCache],
) -> Optional[Dict[str, Any]]:
    """Verify the candidate preprint DOI corresponds to the input article.

    Tries BOTH bioRxiv and medRxiv. The first server that has the DOI is
    authoritative (a DOI belongs to exactly one server). Then performs a
    reverse-match using the preprint's `published` field.

    Returns a dict with keys {server, published_doi, reverse_matched} on
    success, or None on failure.

    Validation rules:
      - Must resolve on bioRxiv OR medRxiv (fetch_details_any_server returns
        a record). If neither server has the DOI → reject.
      - If both `input_doi` and the preprint's `published` field are present,
        they MUST match (case-insensitive). Mismatch → reject.
      - If `input_doi` is absent OR `published` is absent, accept (best
        effort — we can't strictly verify but the candidate came from
        a structured link in EuropePMC).
    """
    hit = fetch_details_any_server(preprint_doi, cache=cache)
    if hit is None:
        logger.debug("step3: candidate %s does not resolve on bioRxiv or medRxiv",
                     preprint_doi)
        return None
    server, details = hit

    published_doi = (details.get("published") or "").strip()
    # bioRxiv uses "NA" or empty for "no published version known"
    if published_doi.upper() in ("", "NA", "N/A"):
        published_doi = ""

    reverse_matched: Optional[bool] = None
    if input_doi and published_doi:
        reverse_matched = _dois_match(input_doi, published_doi)
        if not reverse_matched:
            logger.info(
                "step3: REJECT %s (on %s) — bioRxiv says published=%r "
                "but input doi=%r",
                preprint_doi, server, published_doi, input_doi,
            )
            return None
        logger.debug("step3: candidate %s reverse-matched input DOI %s (on %s)",
                     preprint_doi, input_doi, server)
    else:
        logger.debug(
            "step3: candidate %s accepted on %s without reverse-match "
            "(input_doi=%r, preprint_published=%r)",
            preprint_doi, server, input_doi, published_doi,
        )

    return {
        "server": server,
        "published_doi": published_doi,
        "reverse_matched": reverse_matched,
    }


def query_europe_pmc(
    pmid: str,
    cache: Optional[FileCache] = None,
    input_doi: Optional[str] = None,
) -> StepResult:
    """Look up a PMID in Europe PMC and try to extract bioRxiv preprint DOI.

    Args:
        pmid: PubMed ID of the published article.
        cache: Optional FileCache for HTTP responses.
        input_doi: The published article's DOI, if known. Used for reverse
            validation — a candidate is rejected if its `published` field on
            bioRxiv doesn't match this DOI.
    """
    res = StepResult(step_name="europepmc")
    if not pmid:
        res.error = "no_pmid"
        return res

    res.tried = True

    # Fetch the published article record
    query = f"EXT_ID:{pmid} AND SRC:MED"
    url = (
        f"{_EPMC_SEARCH}?query={urllib.parse.quote(query)}"
        f"&resultType=core&format=json&pageSize=1"
    )
    try:
        data = http_get_json(url, timeout=30, max_retries=2)
    except HttpError as e:
        res.error = f"http_error: {e}"
        return res

    if not data or not isinstance(data, dict):
        return res

    results = ((data.get("resultList") or {}).get("result")) or []
    if not results:
        logger.debug("step3: no EuropePMC record for PMID %s", pmid)
        return res

    raw_match = results[0]
    candidates = _extract_preprint_candidates(raw_match)

    if not candidates:
        res.raw = {
            "has_preprint_comment": False,
            "ext_id": raw_match.get("id"),
            "doi": raw_match.get("doi"),
        }
        return res

    # Try each candidate in order
    tried: List[Dict[str, Any]] = []
    for cand in candidates:
        doi = cand["doi"]
        if not doi and cand["ext_id"]:
            doi = _resolve_extid_to_doi(cand["ext_id"]) or ""
        if not doi:
            tried.append({"candidate": cand, "result": "no_doi"})
            continue
        if not is_biorxiv_or_medrxiv_doi(doi):
            tried.append({"candidate": cand, "result": "not_biorxiv_doi", "doi": doi})
            continue

        validation = _validate_candidate(doi, input_doi=input_doi, cache=cache)
        if validation is None:
            tried.append({"candidate": cand, "result": "rejected", "doi": doi})
            continue

        # Accept
        res.found = True
        res.biorxiv_doi = doi
        res.server = validation["server"]
        res.raw = {
            "preprint_candidates": candidates,
            "chosen_doi": doi,
            "server": validation["server"],
            "published_doi_on_biorxiv": validation["published_doi"],
            "reverse_matched": validation["reverse_matched"],
            "tried": tried,
        }
        return res

    res.raw = {
        "has_preprint_comment": True,
        "preprint_candidates": candidates,
        "tried": tried,
        "all_rejected": True,
    }
    return res
