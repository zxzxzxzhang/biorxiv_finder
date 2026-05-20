"""Detect whether a preprint DOI belongs to bioRxiv or medRxiv.

bioRxiv and medRxiv share the same DOI prefix (10.1101/), so the DOI string
alone cannot distinguish them. We resolve this by querying the bioRxiv
`/details/{server}/{doi}` endpoint on each server; whichever returns a record
is the home server.

The result is cached aggressively because the (DOI → server) mapping is
permanent once published.
"""

from __future__ import annotations
import logging
import re
import urllib.parse
from typing import Optional, Tuple

from .http_utils import http_get_json, HttpError
from .cache import FileCache, TTL_FOUND, TTL_NOT_FOUND


logger = logging.getLogger(__name__)

_DETAILS_BASE = "https://api.biorxiv.org/details"
_SERVERS = ("biorxiv", "medrxiv")

# DOI prefixes used by both bioRxiv and medRxiv
_PREPRINT_PREFIXES = ("10.1101/", "10.64898/")

# DOI prefix -> preprint server name. Covers the major Europe PMC preprint
# sources beyond bioRxiv/medRxiv. Lets a multi-source EuropePMC search (Step 4)
# accept non-bioRxiv preprints (Research Square, arXiv, ChemRxiv, …) and label
# them with the right server name without an extra API call.
_PREPRINT_SERVERS_BY_PREFIX: dict[str, str] = {
    "10.1101/":   "biorxiv",            # bioRxiv (or medRxiv pre-2025); the
    "10.64898/":  "medrxiv",            # bioRxiv API tells them apart
    "10.21203/":  "research_square",    # Nature Portfolio "In Review"
    "10.48550/":  "arxiv",              # incl. q-bio
    "10.26434/":  "chemrxiv",
    "10.20944/":  "preprints_org",      # MDPI Preprints.org
    "10.22541/":  "authorea",
    "10.2139/":   "ssrn",
    "10.31219/":  "osf",                # SocArXiv, etc.
    "10.31234/":  "psyarxiv",
    "10.32942/":  "eartharxiv",
    "10.31223/":  "eartharxiv",
    "10.12688/":  "f1000_research",     # f1000 / wellcome open / gates open
    "10.32388/":  "qeios",
    "10.36227/":  "techrxiv",
}


def is_biorxiv_or_medrxiv_doi(doi: str) -> bool:
    """Return True if `doi` looks like a bioRxiv/medRxiv DOI."""
    if not doi:
        return False
    d = doi.strip().lower()
    return any(d.startswith(p) for p in _PREPRINT_PREFIXES)


def _normalize_preprint_doi(doi: str) -> str:
    """Lowercase a preprint DOI and strip a trailing version suffix (/v1, /v2,
    /v3, ...). Used to compare two DOIs (e.g. a preprint's recorded
    `published_doi` against the article's DOI) without false negatives from
    Research Square's /vN version tags.
    """
    if not doi:
        return ""
    d = doi.strip().lower()
    d = re.sub(r"/v\d+$", "", d)
    return d


def preprint_server_from_doi(doi: str) -> Optional[str]:
    """Map a preprint DOI by prefix to its server name (or None if the prefix
    is not a recognised preprint server).

    For 10.1101/ this returns 'biorxiv' as a placeholder; bioRxiv vs medRxiv
    needs the live `/details` API — use `fetch_details_any_server` when that
    distinction matters.
    """
    if not doi:
        return None
    d = doi.strip().lower()
    for prefix, server in _PREPRINT_SERVERS_BY_PREFIX.items():
        if d.startswith(prefix):
            return server
    return None


def guess_server_from_doi(doi: str) -> Optional[str]:
    """Best-effort server guess from DOI shape — used only as a fallback
    when the live API call fails or is uncertain. NEVER trust this over an
    actual API response.

    Observation:
      - 10.1101/YYYY.MM.DD.NNNNNN     — bioRxiv (6-digit numeric suffix)
      - 10.1101/YYYY.MM.DD.YYNNNNNN   — medRxiv (8-digit suffix; first
                                        2 digits are the year)
      - 10.64898/...                  — medRxiv (new prefix, post-2025)

    Returns "biorxiv", "medrxiv", or None if the shape doesn't fit either.
    """
    if not doi:
        return None
    d = doi.strip().lower()
    # New medRxiv prefix is unambiguous
    if d.startswith("10.64898/"):
        return "medrxiv"
    if not d.startswith("10.1101/"):
        return None
    after = d[len("10.1101/"):]
    parts = after.split(".")
    if len(parts) < 4:
        return None
    suffix = parts[-1]
    if not suffix.isdigit():
        return None
    if len(suffix) == 8:
        return "medrxiv"
    if len(suffix) == 6:
        return "biorxiv"
    return None


def _fetch_details(server: str, doi: str) -> Optional[dict]:
    """Fetch the latest-version record from /details/{server}/{doi}, or None.

    Returns a dict with fields like doi, title, authors, abstract, date,
    version, type, category, published, server. Returns None if:
      - the HTTP request fails;
      - the response has no record for this DOI;
      - the record's `server` field doesn't match the queried server.

    The last check is critical: bioRxiv's API at api.biorxiv.org serves data
    from BOTH bioRxiv and medRxiv from the same backend. Querying
    /details/biorxiv/{medrxiv_doi} may return the medRxiv record anyway. We
    trust only the `server` field embedded in the record itself.
    """
    encoded = urllib.parse.quote(doi.strip(), safe="/")
    url = f"{_DETAILS_BASE}/{server}/{encoded}/na/json"
    try:
        data = http_get_json(url, timeout=30, max_retries=2)
    except HttpError as e:
        logger.warning("server_detection: %s details failed for %s: %s",
                       server, doi, e)
        return None

    if not data or not isinstance(data, dict):
        return None
    msgs = data.get("messages", []) or []
    statuses = [(m or {}).get("status", "").lower() for m in msgs]
    if statuses and all(("no post" in s) or (s == "") for s in statuses):
        return None
    coll = data.get("collection") or []
    if not coll:
        return None
    record = coll[-1] if isinstance(coll[-1], dict) else None
    if record is None:
        return None

    # CRITICAL: trust the record's own `server` field, not the URL we queried.
    # The bioRxiv API may return cross-server records (e.g. /details/biorxiv/
    # returning a medRxiv record). If the server field disagrees, treat this
    # endpoint as a miss and let fetch_details_any_server try the other one.
    record_server = (record.get("server") or "").lower().strip()
    if record_server and record_server != server:
        logger.debug(
            "server_detection: queried /details/%s/%s but record says server=%r; "
            "treating as miss (real home is %s)",
            server, doi, record_server, record_server,
        )
        return None

    return record


def fetch_details_any_server(
    preprint_doi: str,
    cache: Optional[FileCache] = None,
) -> Optional[Tuple[str, dict]]:
    """Try bioRxiv then medRxiv to fetch a preprint's full details.

    Returns (server, details_dict) on success, or None if the DOI is not
    found on either server. This is the *authoritative* way to look up a
    preprint — it answers both "which server?" and "what's the metadata?"
    in one pass, without depending on a separately-cached server hint.

    Caching:
      - Positive cache: stores the server name under "server_of:{doi}"
        (compatible with detect_server's cache key).
      - On cache hit, the cached server is tried FIRST, but if the request
        fails (e.g. transient API error) we still try the other server.
      - Negative cache: stores "" if neither server has the DOI.

    A DOI belongs to exactly one server, so the first successful response
    is authoritative.
    """
    if not preprint_doi:
        return None
    doi = preprint_doi.strip()

    cache_key = f"server_of:{doi}"
    servers_to_try = list(_SERVERS)

    if cache is not None:
        cached = cache.get(cache_key)
        if cached == "":
            # Cached negative — but we may have been wrong; check anyway?
            # Conservative: trust the cache. Negative TTL is short (7d).
            return None
        if cached:
            # Reorder: try the cached server first, then fall back to the other
            servers_to_try = [cached] + [s for s in _SERVERS if s != cached]

    for server in servers_to_try:
        details = _fetch_details(server, doi)
        if details is not None:
            if cache is not None:
                cache.set(cache_key, server, ttl_seconds=TTL_FOUND)
            logger.debug("fetch_details_any_server: %s found on %s", doi, server)
            return (server, details)

    if cache is not None:
        cache.set(cache_key, "", ttl_seconds=TTL_NOT_FOUND)
    logger.debug("fetch_details_any_server: %s not found on either server", doi)
    return None


def detect_server(
    preprint_doi: str,
    cache: Optional[FileCache] = None,
) -> Optional[str]:
    """Decide whether a preprint DOI is on bioRxiv or medRxiv.

    Returns:
        "biorxiv", "medrxiv", or None if neither responds (DOI is invalid,
        withdrawn, or both APIs are unreachable).

    Cache-aware: if the server has already been determined for this DOI,
    returns it without any HTTP request. Otherwise delegates to
    fetch_details_any_server (which DOES fetch details, since they're needed
    to confirm the DOI exists). For callers that need details too, use
    fetch_details_any_server directly to avoid double-fetching later.
    """
    if not preprint_doi:
        return None
    doi = preprint_doi.strip()

    # Fast path: cache hit. Skip the HTTP that fetch_details_any_server would do.
    if cache is not None:
        cached = cache.get(f"server_of:{doi}")
        if cached is not None:
            return cached or None  # "" → None (cached negative)

    hit = fetch_details_any_server(doi, cache=cache)
    return hit[0] if hit else None


def get_preprint_details(
    preprint_doi: str,
    server: Optional[str] = None,
    cache: Optional[FileCache] = None,
) -> Optional[dict]:
    """Get the full bioRxiv/medRxiv record for a preprint DOI.

    If `server` is provided, only that server is queried. If `server` is None,
    both servers are tried (bioRxiv first, then medRxiv).

    Returns the latest version of the record, or None if not found.
    """
    if not preprint_doi:
        return None
    doi = preprint_doi.strip()
    if server is not None:
        return _fetch_details(server, doi)
    hit = fetch_details_any_server(doi, cache=cache)
    return hit[1] if hit else None
