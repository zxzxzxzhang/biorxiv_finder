"""Step 1: bioRxiv `/pubs/{server}/{published_doi}` reverse lookup.

bioRxiv (and medRxiv) self-curate a mapping from published-DOI → preprint-DOI.
This is the most reliable channel when it works.
"""

from __future__ import annotations
import logging
import urllib.parse
from typing import Optional, Dict, Any

from .http_utils import http_get_json, HttpError
from .models import StepResult


logger = logging.getLogger(__name__)

# Both servers; we try biorxiv first, then medrxiv.
_SERVERS = ("biorxiv", "medrxiv")
_BASE = "https://api.biorxiv.org/pubs"


def _try_one_server(server: str, doi: str) -> Optional[Dict[str, Any]]:
    """Returns the matching record dict from /pubs/{server}/{doi}, or None.

    The API returns:
      { "messages": [{"status":"ok","count": N}],
        "collection": [ {preprint_doi, preprint_title, ...}, ... ] }

    URL note: bioRxiv's API expects DOIs with LITERAL slashes in the path
    (the path segment count is part of how the server parses the DOI).
    We use safe="/" so the slash isn't percent-encoded to %2F.
    """
    encoded = urllib.parse.quote(doi.strip(), safe="/")
    url = f"{_BASE}/{server}/{encoded}/na/json"
    try:
        data = http_get_json(url, timeout=30, max_retries=2)
    except HttpError as e:
        logger.warning("bioRxiv pubs %s lookup failed: %s", server, e)
        raise

    if not data or not isinstance(data, dict):
        return None
    # The API returns a "messages" list; even an empty result returns 200 OK
    # with messages = [{"status": "no posts found", "count": 0}]
    msgs = data.get("messages", []) or []
    statuses = [(m or {}).get("status", "").lower() for m in msgs]
    if not statuses or all("no post" in s or s == "" for s in statuses):
        # Definitively not found on this server
        return None

    coll = data.get("collection", []) or []
    if not coll:
        return None
    # When multiple versions exist for the same preprint, the latest is last.
    # Same convention as server_detection._fetch_details.
    last = coll[-1]
    return last if isinstance(last, dict) else None


def query_biorxiv_pubs(published_doi: Optional[str]) -> StepResult:
    """Attempt to find preprint DOI via bioRxiv /pubs endpoint.

    Tries biorxiv first, then medrxiv.
    """
    res = StepResult(step_name="biorxiv_pubs")
    if not published_doi:
        res.tried = False
        res.error = "no_input_doi"
        return res

    res.tried = True
    for server in _SERVERS:
        try:
            rec = _try_one_server(server, published_doi)
        except HttpError as e:
            res.error = f"http_error_{server}: {e}"
            # Don't return yet — still try the other server
            continue
        if rec:
            # CRITICAL: trust the record's own `server` field, not the URL
            # we queried. The bioRxiv backend can return cross-server records
            # (e.g. /pubs/biorxiv/ may return a medRxiv preprint). If the
            # record's server disagrees with our query, treat this server as
            # a miss and let the loop try the other one.
            rec_server = (rec.get("preprint_server") or rec.get("server") or "").lower().strip()
            if rec_server and rec_server != server:
                logger.debug(
                    "step1: queried /pubs/%s/ but record says server=%r; "
                    "skipping (will try other server)",
                    server, rec_server,
                )
                continue

            biorxiv_doi = (
                rec.get("preprint_doi")
                or rec.get("biorxiv_doi")
                or rec.get("doi")
            )
            if biorxiv_doi:
                res.found = True
                res.biorxiv_doi = biorxiv_doi.strip()
                # Use the record's own server if present, else our query
                res.server = rec_server or server
                res.raw = rec
                # Clear any earlier error from the other server
                res.error = None
                return res

    # Neither server returned a hit
    return res
