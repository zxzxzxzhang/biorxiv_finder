"""CrossRef helpers — small, focused queries beyond what Step 2 already does.

Currently exposes `is_preprint_of(doi)`: given a preprint DOI, return the
DOI of the journal article it was eventually published as (via CrossRef's
`relation.is-preprint-of`), or None if the preprint isn't linked to a
published version.

Used by Step 4 / Step 6 to reject candidate preprints that are already
published as a *different* article — see the ARF3 false-positive class
documented in the plan.
"""
from __future__ import annotations

import logging
import urllib.parse
from typing import Optional

from .http_utils import http_get_json, HttpError
from .cache import FileCache, TTL_FOUND, TTL_NOT_FOUND


logger = logging.getLogger(__name__)

_CR_WORKS_BASE = "https://api.crossref.org/works"
_CACHE_KEY_PREFIX = "crossref_isof:v1"


def is_preprint_of(doi: str,
                   cache: Optional[FileCache] = None,
                   timeout: int = 15) -> Optional[str]:
    """Return the journal-article DOI this preprint was published as, or
    None if the preprint has no `relation.is-preprint-of` entry in
    CrossRef (or the CrossRef lookup fails).

    Lookups are cached: a hit caches the linked DOI for `TTL_FOUND`; a
    miss caches `None` for `TTL_NOT_FOUND` to avoid re-querying.

    Treats CrossRef 404 as "no record" (returns None) rather than an
    error — many preprint DOIs simply aren't registered with CrossRef.
    """
    if not doi:
        return None
    key = f"{_CACHE_KEY_PREFIX}:{doi.strip().lower()}"

    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            # Sentinel: we cache `None` as the JSON null; cache.get returns
            # None both for "not in cache" and "cached as None". Use a
            # wrapper dict to disambiguate.
            if isinstance(cached, dict) and "v" in cached:
                return cached["v"]

    url = f"{_CR_WORKS_BASE}/{urllib.parse.quote(doi.strip(), safe='')}"
    try:
        data = http_get_json(url, timeout=timeout, max_retries=2)
    except HttpError as e:
        if e.status == 404:
            if cache is not None:
                cache.set(key, {"v": None}, ttl_seconds=TTL_NOT_FOUND)
            return None
        logger.debug("crossref is_preprint_of failed for %s: %s", doi, e)
        return None

    msg = (data or {}).get("message") or {}
    relations = (msg.get("relation") or {})
    items = relations.get("is-preprint-of") or []
    pub_doi: Optional[str] = None
    for item in items:
        if not isinstance(item, dict):
            continue
        if (item.get("id-type") or "").lower() == "doi":
            cand = (item.get("id") or "").strip()
            if cand:
                pub_doi = cand
                break

    if cache is not None:
        cache.set(key, {"v": pub_doi},
                  ttl_seconds=TTL_FOUND if pub_doi else TTL_NOT_FOUND)
    return pub_doi
