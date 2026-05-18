"""Step 2: CrossRef `relation.has-preprint` field.

When a publisher registers DOI metadata with CrossRef, they may include a
"has-preprint" relation pointing to the preprint DOI. This is independent of
bioRxiv's own self-curated mapping, so it picks up cases that Step 1 misses
(and vice versa).
"""

from __future__ import annotations
import logging
import urllib.parse
from typing import Optional, Dict, Any, List

from .http_utils import http_get_json, HttpError
from .models import StepResult
from .server_detection import (
    is_biorxiv_or_medrxiv_doi,
    detect_server,
    guess_server_from_doi,
)
from .cache import FileCache


logger = logging.getLogger(__name__)

_CROSSREF_BASE = "https://api.crossref.org/works"


def _extract_preprint_dois(crossref_msg: Dict[str, Any]) -> List[Dict[str, str]]:
    """Look at relation.has-preprint, return list of {doi, asserted_by}."""
    out: List[Dict[str, str]] = []
    rel = (crossref_msg or {}).get("relation") or {}
    items = rel.get("has-preprint") or []
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        id_type = (item.get("id-type") or "").lower()
        if id_type != "doi":
            continue
        v = (item.get("id") or "").strip().lower()
        if not v:
            continue
        out.append({"doi": v, "asserted_by": item.get("asserted-by", "")})
    return out


def query_crossref(
    published_doi: Optional[str],
    cache: Optional[FileCache] = None,
) -> StepResult:
    """Check CrossRef relation.has-preprint for a bioRxiv/medRxiv DOI."""
    res = StepResult(step_name="crossref")
    if not published_doi:
        res.error = "no_input_doi"
        return res

    res.tried = True
    encoded = urllib.parse.quote(published_doi.strip(), safe="/")
    url = f"{_CROSSREF_BASE}/{encoded}"

    try:
        data = http_get_json(
            url,
            timeout=30,
            max_retries=2,
            # CrossRef accepts a polite-pool with mailto in UA; UA is set in http_utils
        )
    except HttpError as e:
        res.error = f"http_error: {e}"
        return res

    if not data or not isinstance(data, dict):
        return res

    msg = data.get("message") or {}
    candidates = _extract_preprint_dois(msg)

    if not candidates:
        # Save raw for debugging only (small)
        res.raw = {"has_preprint": []}
        return res

    # Prefer preprints with a bioRxiv/medRxiv DOI prefix
    preprint_hits = [c for c in candidates if is_biorxiv_or_medrxiv_doi(c["doi"])]
    chosen: Optional[Dict[str, str]] = None
    if preprint_hits:
        chosen = preprint_hits[0]
    if not chosen:
        # No bioRxiv/medRxiv hit, but other preprint platforms might appear
        res.raw = {"has_preprint": candidates}
        return res

    res.found = True
    res.biorxiv_doi = chosen["doi"]
    # CrossRef doesn't tell us which server (biorxiv vs medrxiv). Probe via
    # bioRxiv's details API to be accurate. If detection fails (network /
    # transient API issue), fall back to a DOI-shape heuristic, and only as a
    # last resort default to "biorxiv".
    server = detect_server(chosen["doi"], cache=cache)
    server_source = "detect_server"
    if server is None:
        guess = guess_server_from_doi(chosen["doi"])
        if guess is not None:
            server = guess
            server_source = "doi_shape_heuristic"
            logger.info(
                "step2: detect_server returned None for %s, guessing %s from DOI shape",
                chosen["doi"], guess,
            )
        else:
            server = "biorxiv"
            server_source = "default_fallback"
    res.server = server
    res.raw = {
        "has_preprint": candidates,
        "chosen": chosen,
        "server_detection": server,
        "server_source": server_source,
    }
    return res
