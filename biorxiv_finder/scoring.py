"""Compensatory match decision for Steps 4 & 6.

The original pipeline used three hard AND gates:

    accepted = (title_sim >= 0.75) AND authors_ok AND date_ok

That is fragile — a single near-miss on any axis kills a true match, even
when the other signals are overwhelming. This module replaces it with a
*compensatory* rule: a weak title can be rescued by a strong semantic
abstract match, and a near-identical abstract can even override the author
gate (recovering preprints whose author list changed before publication).

The thresholds are deliberately conservative defaults; calibrate them with
tools/calibrate_thresholds.py against Step 5 reverse-validated ground truth.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Thresholds:
    """Tunable acceptance thresholds. See module docstring for calibration."""

    # Title alone is conclusive (preserves the original behavior).
    title_strong: float = 0.75
    # A "weak but real" title — only accepted with abstract support.
    title_pair: float = 0.55
    # Abstract alone (with author overlap + corroboration) is conclusive.
    # NB: SPECTER2 cosines are compressed — two *different* papers in the same
    # subfield routinely score ~0.92-0.94. The old 0.92 threshold sat inside
    # that noise band and let generic review abstracts match unrelated
    # research preprints. 0.95 lifts it clear of same-subfield similarity.
    abstract_strong: float = 0.95
    # Abstract level that can rescue a weak title.
    abstract_pair: float = 0.85
    # Abstract so close the texts are effectively identical — accepted even
    # when author overlap fails (author lists do change before publication).
    abstract_override: float = 0.97
    # The abstract_strong band (abstract_strong..abstract_override) is still
    # inside SPECTER2's same-subfield range, so a match there must be
    # *corroborated* by either a non-trivial title overlap (>= title_corrob)
    # or a strong author-surname overlap (>= author_overlap_strong).
    title_corrob: float = 0.30
    author_overlap_strong: int = 4


DEFAULT_THRESHOLDS = Thresholds()


@dataclass(frozen=True)
class Decision:
    """Outcome of a match decision."""

    accepted: bool
    # Short machine-readable tag for the winning (or losing) rule, e.g.
    # "title_strong", "abstract_override", "below_thresholds".
    reason: str


# ----------------------------------------------------------------------
# Hard rules — deterministic checks that complement the fuzzy thresholds.
# Modelled on PreprintMatch (Roberts et al., PLOS ONE 2023), which uses the
# same "first-N abstract words" / "pre-colon title" exact-match heuristics.
# ----------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_words(text: str) -> list:
    """Lowercase, strip diacritics, split into alphanumeric word tokens."""
    if not text:
        return []
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return _WORD_RE.findall(t)


def abstract_prefix_match(a_abstract: str, b_abstract: str,
                          n_words: int = 12) -> bool:
    """True if the first `n_words` of both abstracts are identical (normalized).

    A preprint and its published version almost always share a verbatim
    abstract opening even when the title or author list diverged — a
    near-conclusive "same paper" signal that SPECTER2 cosine alone can miss
    when the rest of the abstract was edited.
    """
    aw = _norm_words(a_abstract)[:n_words]
    bw = _norm_words(b_abstract)[:n_words]
    return len(aw) == n_words and aw == bw


def title_colon_match(a_title: str, b_title: str) -> bool:
    """True if the segment before the first colon matches (normalized).

    Tool/method papers keep a stable "ToolName: descriptive subtitle" form;
    the pre-colon name is a strong corroborating signal even when the rest of
    the title was reworded. Only fires when at least one title has a colon.
    """
    if ":" not in (a_title or "") and ":" not in (b_title or ""):
        return False
    pa = _norm_words((a_title or "").split(":")[0])
    pb = _norm_words((b_title or "").split(":")[0])
    if not pa or pa != pb:
        return False
    # Require a non-trivial name: >=2 words, or a single >=4-char token.
    return len(pa) >= 2 or len(pa[0]) >= 4


def decide_match(
    title_sim: float,
    abstract_sim: Optional[float],
    authors_ok: bool,
    date_ok: bool,
    author_overlap: int = 0,
    hard_title: bool = False,
    hard_abstract: bool = False,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> Decision:
    """Decide whether a candidate preprint matches the article.

    Args:
        title_sim:     [0,1] lexical title similarity.
        abstract_sim:  [0,1] SPECTER2 cosine similarity, or None when no
                       embedding is available (deps missing, abstract empty,
                       or candidate has no stored vector). When None, only the
                       title-based path can fire — i.e. legacy behavior.
        authors_ok:    whether author-surname overlap passed.
        date_ok:       whether preprint→publication timing is plausible.
        author_overlap: count of shared author surnames. Used to corroborate
                       the abstract_strong band; defaults to 0 (callers that
                       don't supply it fall back to the title corroboration).
        hard_title:    H2 hard rule — pre-colon title segment matched exactly
                       (see `title_colon_match`). Treated as a strong title.
        hard_abstract: H1 hard rule — abstract openings matched verbatim (see
                       `abstract_prefix_match`). Conclusive; bypasses authors.

    Acceptance paths (first match wins):
        date_implausible            -> reject (always required)
        abstract_prefix             -> accept (H1, even without authors_ok)
        abstract_override           -> accept, even without authors_ok
        author_overlap_insufficient -> reject (gates the remaining paths)
        title_strong                -> accept
        title_colon                 -> accept (H2)
        abstract_strong             -> accept (needs corroboration)
        abstract_strong_uncorroborated -> reject (strong abstract, but a weak
                                       title AND weak authors — same-subfield
                                       false-positive risk)
        title_abstract_pair         -> accept
        below_thresholds            -> reject
    """
    if not date_ok:
        return Decision(False, "date_implausible")

    # H1 hard rule: a verbatim abstract opening is conclusive on its own.
    if hard_abstract:
        return Decision(True, "abstract_prefix")

    has_abs = abstract_sim is not None

    # Author-override: a near-identical abstract is conclusive on its own.
    if has_abs and abstract_sim >= thresholds.abstract_override:
        return Decision(True, "abstract_override")

    # Every remaining path requires author overlap — it is the precision
    # anchor that keeps fuzzy title/abstract matches honest.
    if not authors_ok:
        return Decision(False, "author_overlap_insufficient")

    if title_sim >= thresholds.title_strong:
        return Decision(True, "title_strong")

    # H2 hard rule: an exact pre-colon title (tool/method name) is a strong
    # title signal — but, unlike H1, still gated by author overlap.
    if hard_title:
        return Decision(True, "title_colon")

    if has_abs:
        if abstract_sim >= thresholds.abstract_strong:
            # A strong-but-not-override abstract sits in SPECTER2's
            # same-subfield band; require corroboration so a generic
            # review/perspective abstract can't match an unrelated preprint.
            corroborated = (
                title_sim >= thresholds.title_corrob
                or author_overlap >= thresholds.author_overlap_strong
            )
            if corroborated:
                return Decision(True, "abstract_strong")
            return Decision(False, "abstract_strong_uncorroborated")
        if (title_sim >= thresholds.title_pair
                and abstract_sim >= thresholds.abstract_pair):
            return Decision(True, "title_abstract_pair")

    return Decision(False, "below_thresholds")


def match_rank(title_sim: float, abstract_sim: Optional[float]) -> float:
    """Sort key for choosing the best among several accepted candidates.

    Higher is better. When an abstract embedding is available we blend both
    signals equally; otherwise we fall back to title similarity alone (so the
    ranking matches legacy behavior when embeddings are disabled).
    """
    if abstract_sim is None:
        return title_sim
    return 0.5 * title_sim + 0.5 * abstract_sim
