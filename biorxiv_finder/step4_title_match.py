"""Step 4: Title + author matching against EuropePMC preprint corpus.

When Steps 1-3 all miss, it's possible the paper does have a preprint on
bioRxiv/medRxiv but no metadata source has recorded the relationship yet.
For papers in journals where preprint culture is established (Nature, Cell,
Science families), this is actually the most common reason for misses.

Strategy:
  1. Search EuropePMC for ALL preprints by the same first/last author(s).
     We do NOT require an exact title match in the query — preprint titles
     often differ from the final published version (rewording, dropping
     subtitles, "...by X mechanism" being added/removed, etc.).
  2. For each returned preprint, score against the published article on
     title similarity + author overlap + date sanity.
  3. Accept only if all three pass.
  4. Verify the chosen DOI resolves on bioRxiv/medRxiv.

Title similarity threshold: 0.75 (Python SequenceMatcher).
Reference: Badalova & Tunca, "PreprintToPaper dataset: connecting bioRxiv
preprints with journal publications", Nature Scientific Data 2026
(arXiv:2510.01783). They calibrated this threshold against confirmed
preprint-publication pairs from bioRxiv's own metadata.

Confidence level: "medium" — this is a fuzzy match, not a structured link
like Steps 1-3. We flag matches as `confidence=medium` so downstream users
can decide whether to trust them.
"""

from __future__ import annotations
import difflib
import logging
import re
import unicodedata
import urllib.parse
from typing import Optional, List, Dict, Any, Set, Tuple

from .http_utils import http_get_json, HttpError
from .models import StepResult, ArticleMeta
from .server_detection import (
    is_biorxiv_or_medrxiv_doi, fetch_details_any_server,
    preprint_server_from_doi, _normalize_preprint_doi,
)
from .crossref_utils import is_preprint_of
from .cache import FileCache
from .scoring import (
    decide_match, match_rank, abstract_prefix_match, title_colon_match,
)
from .embedding import cosine, get_embedder


logger = logging.getLogger(__name__)

_EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# Tunable thresholds. Calibrated against the PreprintToPaper dataset.
TITLE_SIM_THRESHOLD = 0.75          # SequenceMatcher; 0.75 is the literature default
AUTHOR_OVERLAP_MIN_ABS = 3          # absolute floor: at least 3 shared surnames
AUTHOR_OVERLAP_MIN_FRACTION = 0.5   # AND 50%+ of the shorter list
# Exactly-2 overlap is too weak in isolation — two common surnames (Wang, Li,
# Smith) drawn from a large roster overlap by chance. We trust overlap==2 only
# when it covers MOST of *both* author lists (a small-team paper fully
# matched, not 2 picks from a crowd).
AUTHOR_OVERLAP_PAIR_FRACTION = 0.66
# Preprints can sit unpublished for 4-5 years (especially COVID-era backlogs:
# a 2021 preprint published in 2025 isn't unusual). The earlier 3-year window
# was rejecting legitimate matches. Title-similarity + author-overlap remain
# the primary precision guards; date is just a sanity check.
DATE_WINDOW_YEARS_BACK = 6          # preprint can be up to 6 years before pub
DATE_WINDOW_MONTHS_AFTER = 12       # or up to 12 months after (occasional)

# Total candidates we'll evaluate per query (across paginated fetches).
# Bumped from the original 50 because common surnames (wang, li, kim) easily
# fill a single page with the WRONG preprints, leaving the real one on page 2+.
MAX_CANDIDATES_PER_QUERY = 200
# Per-page size for the EPMC API. EPMC max is 1000 but we paginate gently.
_EPMC_PAGE_SIZE = 100
# Cap on pagination to bound worst-case latency / API politeness.
_EPMC_MAX_PAGES = 3


# ----------------------------------------------------------------------
# Title normalization & similarity
# ----------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def _normalize_title(s: str) -> str:
    """Lowercase + strip diacritics + remove punctuation + collapse spaces."""
    if not s:
        return ""
    # Strip diacritics: "Brönsted" → "Bronsted"
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


# ----------------------------------------------------------------------
# Title-token extraction for query narrowing
# ----------------------------------------------------------------------

# Stopwords + generic research filler. These appear in every other paper title
# and add no discriminative value when narrowing an EPMC search.
_TITLE_STOPWORDS = frozenset({
    # function words
    "a", "an", "the", "of", "in", "on", "at", "by", "for", "with", "to",
    "from", "as", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did",
    "via", "into", "onto", "off", "out", "up", "down",
    "across", "among", "between", "within", "during",
    "after", "before", "than", "then", "also", "not", "no",
    # generic research nouns
    "study", "studies", "analysis", "analyses", "approach", "approaches",
    "data", "method", "methods", "result", "results",
    "paper", "report", "reports", "review", "reviews",
    "model", "models", "modeling", "modelling", "system", "systems",
    "novel", "new",
    "role", "roles", "function", "functional",
    "effect", "effects", "impact", "evidence",
    "case", "cases", "evaluation",
    "using", "based", "toward", "towards",
    # over-broad biomedical
    "gene", "genes", "protein", "proteins",
    "cell", "cells", "tissue", "tissues",
    "human", "humans", "mouse", "mice", "rat", "rats",
    "patient", "patients", "subjects",
    "expression", "regulation", "regulator", "regulatory",
    "disease", "diseases",
})

# Minimum length for a title token to count as "distinctive."
_TITLE_TOKEN_MIN_LEN = 6


def _extract_title_tokens(title: str, max_n: int = 2) -> List[str]:
    """Pick up to max_n distinctive title words for narrowing the EPMC query.

    Used to convert a too-loose author-only EPMC query like
        AUTH:"wang" AND AUTH:"li" AND SRC:PPR
    (which returns thousands of unrelated preprints by any Wang+Li pair)
    into a discriminating query like
        AUTH:"wang" AND AUTH:"li" AND TITLE:"cardiomyocyte" AND SRC:PPR.

    Heuristic: lowercase + strip diacritics + drop stopwords + require length
    ≥ _TITLE_TOKEN_MIN_LEN. Sort by length desc — longer technical terms are
    more distinctive ("cardiomyocyte" beats "cardiac"). Take top max_n.

    Returns [] if not enough distinctive tokens. Caller should then fall back
    to an author-only query.
    """
    if not title:
        return []
    norm = _normalize_title(title)
    seen: Set[str] = set()
    keep: List[str] = []
    for tok in norm.split():
        if len(tok) < _TITLE_TOKEN_MIN_LEN:
            continue
        if tok in _TITLE_STOPWORDS:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        keep.append(tok)
    keep.sort(key=lambda t: (-len(t), t))
    return keep[:max_n]


def title_similarity(a: str, b: str) -> float:
    """Return [0, 1] similarity between two titles.

    We combine two signals to be robust:
      - SequenceMatcher.ratio() on the normalized strings (good for word order)
      - Jaccard on token sets (good when one side has extra words)
    Return the max of the two.
    """
    na, nb = _normalize_title(a), _normalize_title(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    seq = difflib.SequenceMatcher(a=na, b=nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    if ta and tb:
        jacc = len(ta & tb) / len(ta | tb)
    else:
        jacc = 0.0
    return max(seq, jacc)


# ----------------------------------------------------------------------
# Author surname extraction & overlap
# ----------------------------------------------------------------------

def _normalize_surname(s: str) -> str:
    """Lowercase + strip diacritics + remove punctuation.

    Note: we do NOT drop "particles" (de, van, von, le, la, …) here, because
    they're also valid surnames in some cultures (e.g. Vietnamese "Le",
    French "Le", Mandarin Pinyin "Le" 李). Particle stripping is handled by
    `_surnames_from_epmc_authorstring` which has context (it knows it's
    looking at "de la Cruz" with multiple tokens before initials).
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = _PUNCT_RE.sub("", s)
    s = s.strip()
    return s


# Particles that may appear as connectors in compound names like
# "van der Berg" or "de la Cruz". When extracting from author strings,
# we strip these from the BEGINNING of a multi-token surname so that
# "van Berg" and "Berg" match. We DO NOT remove them when they appear
# as standalone surnames (Vietnamese "Le", "La", Chinese "De", etc.).
_NAME_PARTICLES = frozenset({
    "de", "del", "della", "der", "van", "von",
    "le", "la", "el", "den", "du", "da", "di",
})


def _surnames_from_article(article: ArticleMeta) -> Set[str]:
    """Extract surname set from a parsed PubMed article."""
    out: Set[str] = set()
    for a in article.authors:
        n = _normalize_surname(a.last_name)
        if n:
            out.add(n)
    return out


def _surnames_from_epmc_authorstring(author_string: str) -> Set[str]:
    """EuropePMC returns authors as 'LastName F.; LastName F.; ...'.

    NOTE on separators: EuropePMC uses ';' for **published-paper**
    authorStrings ("Smith J; Jones A; Garcia M.") but ',' for **preprint**
    authorStrings ("Smith J, Jones A, Garcia M."). We normalize the latter
    so the rest of the parser is separator-agnostic.

    We split on ';' and parse each chunk. For compound surnames with
    leading particles ("van der Berg M", "de la Cruz J"), we add both the
    full surname and the particle-stripped tail to the set, so that
    "Berg" / "van der Berg" or "Cruz" / "de la Cruz" both match.

    For SINGLE-token surnames ("Le X", "La Y"), we keep them as-is.
    These can be Vietnamese/Chinese/etc. real surnames; dropping them
    would lose those authors.
    """
    if not author_string:
        return set()
    # Preprint format from EPMC uses commas instead of semicolons.
    if ";" not in author_string and "," in author_string:
        author_string = author_string.replace(",", ";")
    out: Set[str] = set()
    for chunk in author_string.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        # Walk tokens until we hit initials (1-2 uppercase chars).
        tokens = chunk.split()
        last_tokens: List[str] = []
        for tok in tokens:
            # Initials look like "J", "JA", "J.A.", "J-A"
            t = tok.replace(".", "").replace("-", "")
            if len(t) <= 2 and t.isalpha() and t.isupper():
                break
            last_tokens.append(tok)
        if not last_tokens:
            last_tokens = [tokens[0]]

        if len(last_tokens) == 1:
            # Single token surname: keep as-is (don't strip particles —
            # single-token "Le" might be a real Vietnamese surname).
            n = _normalize_surname(last_tokens[0])
            if n:
                out.add(n)
        else:
            # Multi-token surname (e.g. "van der Berg"):
            #   - Add the full joined form     → "vanderberg"
            #   - Strip leading particles      → "berg"
            # Either spelling will match if input/source uses one or the other.
            full = _normalize_surname(" ".join(last_tokens))
            if full:
                out.add(full)
            # Strip leading particles
            tail_tokens = list(last_tokens)
            while tail_tokens and _normalize_surname(tail_tokens[0]) in _NAME_PARTICLES:
                tail_tokens.pop(0)
            if tail_tokens:
                tail = _normalize_surname(" ".join(tail_tokens))
                if tail and tail != full:
                    out.add(tail)
    return out


def author_overlap(article_surnames: Set[str], cand_surnames: Set[str]) -> int:
    """Number of shared surnames (after normalization)."""
    return len(article_surnames & cand_surnames)


def is_author_overlap_sufficient(
    overlap: int,
    article_n: int,
    cand_n: int,
) -> bool:
    """Decide if `overlap` shared surnames is enough.

    Accept if EITHER:
      - overlap >= AUTHOR_OVERLAP_MIN_ABS (3) AND
        overlap / min(article_n, cand_n) >= AUTHOR_OVERLAP_MIN_FRACTION; or
      - overlap == 2 AND it covers >= AUTHOR_OVERLAP_PAIR_FRACTION of BOTH
        author lists — a small-team paper matched in full, not 2 common
        surnames coincidentally drawn from a large roster.
    """
    smaller = min(article_n, cand_n) if article_n and cand_n else max(article_n, cand_n, 1)
    if overlap >= AUTHOR_OVERLAP_MIN_ABS:
        return overlap / smaller >= AUTHOR_OVERLAP_MIN_FRACTION
    if overlap == 2 and article_n and cand_n:
        return (overlap / article_n >= AUTHOR_OVERLAP_PAIR_FRACTION
                and overlap / cand_n >= AUTHOR_OVERLAP_PAIR_FRACTION)
    return False


# ----------------------------------------------------------------------
# Date sanity
# ----------------------------------------------------------------------

def _parse_year(value: Any) -> Optional[int]:
    if value is None:
        return None
    s = str(value).strip()
    m = re.search(r"\b(19|20)\d{2}\b", s)
    return int(m.group(0)) if m else None


def date_sane(article_year: Optional[int], cand_year: Any) -> bool:
    """Plausible preprint→publication timing.

    If we can't determine years, return True (don't reject on missing data).
    """
    cy = _parse_year(cand_year)
    ay = article_year
    if not cy or not ay:
        return True
    diff = ay - cy  # positive = preprint earlier than publication
    # Acceptable window: preprint can be up to 3y before, or 1y after, the
    # published article. Negative diff means preprint is after pub date —
    # uncommon but happens.
    return (-DATE_WINDOW_MONTHS_AFTER / 12 <= diff <= DATE_WINDOW_YEARS_BACK)


# ----------------------------------------------------------------------
# EuropePMC search
# ----------------------------------------------------------------------

def _build_search_query(
    article: ArticleMeta,
    include_title_tokens: bool = False,
) -> Optional[str]:
    """Build an EuropePMC AUTH-anchored query restricted to preprints.

    Anchoring on FIRST and LAST author surnames (which rarely change between
    preprint and published version) lets us cast a wider net than a TITLE
    query would. Client-side scoring then filters by title similarity.

    When `include_title_tokens=True`, also AND in up to 2 distinctive title
    tokens. This is the *narrowed* query, used first to defeat common-surname
    drowning (AUTH:"wang" AND AUTH:"li" returns thousands of unrelated PPRs).
    Caller should fall back to `include_title_tokens=False` if narrowed
    returns 0 — preprint titles can diverge enough that no token survives.

    Returns None if the article doesn't have enough info to query.
    """
    if not article.authors:
        return None

    surnames_in_query: List[str] = []

    # First author — usually did most of the work; rarely changes
    first_last = (article.authors[0].last_name or "").strip()
    first_norm = _normalize_surname(first_last)
    if first_norm:
        surnames_in_query.append(first_norm)

    # Last author (typically the PI / corresponding author) — anchor to
    # specific research group. Only add if different from first author.
    if len(article.authors) > 1:
        last_last = (article.authors[-1].last_name or "").strip()
        last_norm = _normalize_surname(last_last)
        if last_norm and last_norm != first_norm:
            surnames_in_query.append(last_norm)

    if not surnames_in_query:
        return None

    # AND together all anchor authors
    parts: List[str] = [f'AUTH:"{s}"' for s in surnames_in_query]

    if include_title_tokens:
        for tok in _extract_title_tokens(article.title, max_n=2):
            parts.append(f'TITLE:"{tok}"')

    return " AND ".join(parts) + " AND SRC:PPR"


def _build_last_author_only_query(article: ArticleMeta) -> Optional[str]:
    """Third-stage fallback query: anchor on the LAST author (typically PI /
    corresponding author — research group rarely changes between preprint
    and publication) + up to 3 distinctive title tokens. Used only when the
    first two query stages return 0, when the first-author surname has
    changed (e.g. student → postdoc move) but the lab hasn't.

    Wider net than the two-author query; we compensate by demanding 3 title
    tokens instead of 2 to keep client-side precision in `decide_match`.
    """
    if not article.authors:
        return None
    last_last = (article.authors[-1].last_name or "").strip()
    last_norm = _normalize_surname(last_last)
    if not last_norm:
        return None
    tokens = _extract_title_tokens(article.title, max_n=3)
    if len(tokens) < 3:
        # Fewer than 3 distinctive tokens — falling back to last-author-only
        # alone is too broad; bail.
        return None
    parts = [f'AUTH:"{last_norm}"'] + [f'TITLE:"{t}"' for t in tokens]
    return " AND ".join(parts) + " AND SRC:PPR"


def _search_epmc_preprints(
    query: str,
    cache: Optional[FileCache] = None,
) -> List[Dict[str, Any]]:
    """Issue an EuropePMC search, paginating via cursorMark up to
    MAX_CANDIDATES_PER_QUERY results.

    Pagination matters for common surnames: AUTH:"wang" AND AUTH:"li" returns
    thousands of unrelated preprints; the relevant one frequently sits on
    page 2-4. Bumping pageSize alone hits a 100-result soft cap.
    """
    # v4: resultType=core so each result carries abstractText (needed for
    # SPECTER2 abstract embeddings). v3 cache entries lack the abstract field.
    cache_key = f"step4_search:v4:{query}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached or []

    trimmed: List[Dict[str, Any]] = []
    seen_dois: Set[str] = set()
    cursor = "*"
    for page_idx in range(_EPMC_MAX_PAGES):
        page_size = min(_EPMC_PAGE_SIZE, MAX_CANDIDATES_PER_QUERY - len(trimmed))
        if page_size <= 0:
            break
        url = (
            f"{_EPMC_SEARCH}?query={urllib.parse.quote(query)}"
            f"&resultType=core&format=json&pageSize={page_size}"
            f"&cursorMark={urllib.parse.quote(cursor)}"
        )
        try:
            data = http_get_json(url, timeout=30, max_retries=2)
        except HttpError as e:
            logger.warning("step4: EuropePMC search failed (page %d): %s",
                           page_idx + 1, e)
            break

        results = ((data or {}).get("resultList") or {}).get("result") or []
        if not results:
            break
        for r in results:
            if not isinstance(r, dict):
                continue
            doi = (r.get("doi") or "").strip()
            # Defensively dedupe across pages — EPMC occasionally repeats
            if doi and doi.lower() in seen_dois:
                continue
            if doi:
                seen_dois.add(doi.lower())
            trimmed.append({
                "doi": doi,
                "title": (r.get("title") or "").strip(),
                "abstract": (r.get("abstractText") or "").strip(),
                "authorString": (r.get("authorString") or "").strip(),
                "pubYear": r.get("pubYear"),
                "firstPublicationDate": r.get("firstPublicationDate"),
                "source": (r.get("source") or "").strip(),
                "pmid": (r.get("pmid") or "").strip(),
            })
            if len(trimmed) >= MAX_CANDIDATES_PER_QUERY:
                break

        # Advance cursor; if EPMC has no more pages or repeats, stop.
        next_cursor = ((data or {}).get("nextCursorMark") or "").strip()
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor

    if cache is not None:
        # Negative results cached for shorter (preprint may appear later)
        from .cache import TTL_FOUND, TTL_NOT_FOUND
        ttl = TTL_FOUND if trimmed else TTL_NOT_FOUND
        cache.set(cache_key, trimmed, ttl_seconds=ttl)
    return trimmed


# ----------------------------------------------------------------------
# Candidate embeddings
# ----------------------------------------------------------------------

# Cache version for per-DOI candidate SPECTER2 vectors.
_EMB_CACHE_VERSION = "v1"


def _attach_candidate_embeddings(
    candidates: List[Dict[str, Any]],
    cache: Optional[FileCache] = None,
) -> None:
    """Compute (and cache) a SPECTER2 embedding for each candidate, in place.

    Each candidate dict gains an `_embedding` key: a list[float] vector, or
    None when the candidate has no usable text or embeddings are unavailable.
    Vectors are cached per DOI in the FileCache, so overlapping author queries
    across articles reuse them instead of re-encoding.
    """
    embedder = get_embedder()
    if embedder is None:
        return

    from .cache import TTL_FOUND

    to_encode: List[Tuple[int, Tuple[str, str]]] = []
    for idx, cand in enumerate(candidates):
        doi = (cand.get("doi") or "").strip().lower()
        title = cand.get("title") or ""
        abstract = cand.get("abstract") or ""
        if not title and not abstract:
            cand["_embedding"] = None
            continue
        if cache is not None and doi:
            cached = cache.get(f"step4_emb:{_EMB_CACHE_VERSION}:{doi}")
            if cached is not None:
                cand["_embedding"] = cached or None
                continue
        to_encode.append((idx, (title, abstract)))

    if not to_encode:
        return

    vectors = embedder.encode([item for _i, item in to_encode])
    for (idx, _item), vec in zip(to_encode, vectors):
        vec_list = vec.tolist()
        candidates[idx]["_embedding"] = vec_list
        doi = (candidates[idx].get("doi") or "").strip().lower()
        if cache is not None and doi:
            cache.set(f"step4_emb:{_EMB_CACHE_VERSION}:{doi}", vec_list,
                      ttl_seconds=TTL_FOUND)


# ----------------------------------------------------------------------
# Per-candidate scoring
# ----------------------------------------------------------------------

def score_candidate(
    article: ArticleMeta,
    cand: Dict[str, Any],
    article_embedding=None,
) -> Dict[str, Any]:
    """Compute per-criterion scores and an overall acceptance decision.

    When `article_embedding` is supplied and the candidate carries an
    `_embedding` (see `_attach_candidate_embeddings`), SPECTER2 abstract
    similarity feeds into the compensatory `decide_match` rule; otherwise the
    decision is title-only.
    """
    cand_title = cand.get("title", "")
    cand_authors = cand.get("authorString", "")
    cand_year = cand.get("pubYear") or cand.get("firstPublicationDate")

    ts = title_similarity(article.title, cand_title)
    art_surnames = _surnames_from_article(article)
    cand_surnames = _surnames_from_epmc_authorstring(cand_authors)
    overlap = author_overlap(art_surnames, cand_surnames)
    authors_ok = is_author_overlap_sufficient(
        overlap,
        article_n=len(art_surnames),
        cand_n=len(cand_surnames),
    )
    d_ok = date_sane(article.year, cand_year)

    abstract_sim = None
    cand_emb = cand.get("_embedding")
    if article_embedding is not None and cand_emb is not None:
        abstract_sim = cosine(article_embedding, cand_emb)

    # Hard rules: H1 verbatim abstract opening, H2 exact pre-colon title.
    h1 = abstract_prefix_match(article.abstract, cand.get("abstract") or "")
    h2 = title_colon_match(article.title, cand_title)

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
    }


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------

def query_title_match(
    article: ArticleMeta,
    cache: Optional[FileCache] = None,
    article_embedding=None,
    check_published_doi: bool = True,
) -> StepResult:
    """Step 4: find preprint by author-anchored search + client-side scoring.

    `article_embedding` is the article's SPECTER2 vector (title+abstract),
    computed once by the pipeline. When supplied, candidate abstracts are
    embedded and semantic similarity feeds the compensatory match decision.

    `check_published_doi`: when True (default), reject candidate preprints
    that are already published as a *different* article — read from the
    bioRxiv `published` field (for 10.1101/) or CrossRef's
    `relation.is-preprint-of` (for other servers). This catches the ARF3
    failure class where author+topic search hits the wrong paper in a
    research group's series.
    """
    res = StepResult(step_name="title_match")
    # Need title for client-side similarity scoring
    if not article.title or len(article.title) < 15:
        res.error = "title_too_short"
        return res
    if not article.authors:
        res.error = "no_authors"
        return res

    res.tried = True

    # Try narrowed query first (author + 1-2 distinctive title tokens). This
    # rescues the common-surname case (AUTH:"wang" AND AUTH:"li" drowns the
    # real preprint in noise; adding a title token like "cardiomyocyte"
    # immediately surfaces it). Fall back to author-only if narrowed returns
    # nothing — preprint titles can be reworded enough that no shared token
    # survives.
    queries_tried: List[str] = []
    candidates: List[Dict[str, Any]] = []

    narrowed = _build_search_query(article, include_title_tokens=True)
    if narrowed and "TITLE:" in narrowed:
        # Only attempt if title tokens were actually present (else identical
        # to the author-only query and a waste of an HTTP request).
        queries_tried.append(narrowed)
        logger.debug("step4: searching EuropePMC (narrowed): %s", narrowed)
        candidates = _search_epmc_preprints(narrowed, cache=cache)

    if not candidates:
        author_only = _build_search_query(article, include_title_tokens=False)
        if not author_only:
            res.error = "could_not_build_query"
            return res
        if author_only not in queries_tried:
            queries_tried.append(author_only)
            logger.debug("step4: searching EuropePMC (author-only fallback): %s",
                         author_only)
            candidates = _search_epmc_preprints(author_only, cache=cache)

    if not candidates:
        # Third-stage fallback: anchor only on the LAST author (PI / group
        # rarely changes) + 3 distinctive title tokens. Catches papers where
        # the first author changed between preprint and publication.
        last_author_only = _build_last_author_only_query(article)
        if last_author_only and last_author_only not in queries_tried:
            queries_tried.append(last_author_only)
            logger.debug("step4: searching EuropePMC (last-author fallback): %s",
                         last_author_only)
            candidates = _search_epmc_preprints(last_author_only, cache=cache)

    # The last tried query is the one that produced (or failed to produce)
    # the candidates. Keep both for diagnostic visibility.
    query = queries_tried[-1] if queries_tried else None

    if not candidates:
        res.raw = {"n_candidates": 0, "query": query, "queries_tried": queries_tried}
        return res

    # Embed candidate abstracts in one batch (cheap on GPU) so scoring can
    # use SPECTER2 semantic similarity. No-op if embeddings are unavailable.
    if article_embedding is not None:
        _attach_candidate_embeddings(candidates, cache=cache)

    # Score every candidate; collect all ACCEPTED ones ranked, so we can fall
    # through to the next-best when the top one is rejected by the
    # published_doi check (the ARF3 false-positive class: a preprint already
    # published as a *different* journal article).
    scored: List[Dict[str, Any]] = []
    accepted: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []

    for cand in candidates:
        s = score_candidate(article, cand, article_embedding=article_embedding)
        scored.append({
            "doi": cand.get("doi"),
            "title": cand.get("title", "")[:100],
            "score": s,
        })
        if not s["accepted"]:
            continue
        doi = cand.get("doi", "")
        # Accept any recognised preprint server (bioRxiv/medRxiv, Research
        # Square, arXiv, ChemRxiv, Preprints.org, Authorea, SSRN, OSF, ...).
        if not doi or not preprint_server_from_doi(doi):
            continue
        rank = match_rank(s["title_similarity"], s["abstract_similarity"])
        accepted.append((rank, cand, s))

    if not accepted:
        res.raw = {
            "n_candidates": len(candidates),
            "query": query,
            "all_scores": scored[:10],  # cap log size
            "all_rejected": True,
        }
        return res

    accepted.sort(key=lambda t: -t[0])
    article_doi_norm = _normalize_preprint_doi(article.doi or "")
    rejected_for_prior_pub: List[Dict[str, Any]] = []
    best_accepted: Optional[Dict[str, Any]] = None
    best_score: Optional[Dict[str, Any]] = None
    server: Optional[str] = None

    for rank, cand, s in accepted:
        cand_doi = cand["doi"].strip()
        # 1. Resolve server. For bioRxiv/medRxiv hit /details (canonical
        # source); for other servers we trust the prefix mapping.
        if is_biorxiv_or_medrxiv_doi(cand_doi):
            hit = fetch_details_any_server(cand_doi, cache=cache)
            if hit is None:
                logger.debug("step4: candidate %s doesn't resolve on biorxiv/medrxiv", cand_doi)
                continue
            cand_server = hit[0]
            published_doi = ((hit[1] or {}).get("published") or "").strip()
        else:
            cand_server = preprint_server_from_doi(cand_doi) or "unknown"
            # CrossRef `relation.is-preprint-of` — the structured signal
            # that catches "preprint already published as X" for Research
            # Square / arXiv / etc. Skipped if check_published_doi=False.
            published_doi = (is_preprint_of(cand_doi, cache=cache) or "") \
                if check_published_doi else ""

        # 2. published_doi rejection. If this preprint is already linked
        # to a different article, it can't be the preprint of *our* article.
        if check_published_doi and published_doi and article_doi_norm:
            if _normalize_preprint_doi(published_doi) != article_doi_norm:
                rejected_for_prior_pub.append({
                    "doi": cand_doi, "published_doi": published_doi,
                    "title": cand.get("title", "")[:120],
                })
                continue

        best_accepted = cand
        best_score = s
        server = cand_server
        break

    if best_accepted is None:
        res.raw = {
            "n_candidates": len(candidates),
            "query": query,
            "all_scores": scored[:10],
            "all_accepted_were_pre_published": rejected_for_prior_pub[:10]
                if rejected_for_prior_pub else None,
        }
        return res

    doi = best_accepted["doi"].strip()
    res.found = True
    res.biorxiv_doi = doi
    res.server = server
    best_score["server"] = server
    res.raw = {
        "n_candidates": len(candidates),
        "query": query,
        "matched_candidate": {
            "doi": best_accepted.get("doi"),
            "title": best_accepted.get("title"),
            "authorString": best_accepted.get("authorString"),
            "pubYear": best_accepted.get("pubYear"),
        },
        "score": best_score,
    }
    abs_sim = best_score["abstract_similarity"]
    logger.info(
        "step4: title-match found %s for pmid=%s (title_sim=%.2f, "
        "abstract_sim=%s, via=%s, author_overlap=%d, candidates=%d)",
        doi, article.pmid,
        best_score["title_similarity"],
        f"{abs_sim:.2f}" if abs_sim is not None else "n/a",
        best_score["decision_reason"],
        best_score["author_overlap"],
        len(candidates),
    )
    return res
