"""Article filtering by journal name or DOI prefix.

Use this to focus the pipeline on subsets of PubMed articles that are far
more likely to have bioRxiv/medRxiv preprints — e.g. major biomedical
journals where preprint culture is established (Nature, Cell, Science and
their sister journals).

Typical PubMed baseline files cover ALL of PubMed (clinical case reports,
nursing journals, environmental chemistry, etc.). Most of those won't have
preprints. Filtering boosts the effective hit rate dramatically.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

from .models import ArticleMeta


# ----------------------------------------------------------------------
# DOI-prefix tables for the big preprint-friendly publishers.
# A "prefix" is matched as a case-insensitive string prefix on the DOI.
# ----------------------------------------------------------------------

# Nature family — single publisher prefix, but specific sister journals
# use sub-prefixes. We allow the whole 10.1038/ block to keep this simple,
# but also recognize the precise codes for documentation.
NATURE_PREFIXES = (
    "10.1038/",
)

# Nature sister-journal article-code patterns (informational; the umbrella
# 10.1038/ covers all of these).
_NATURE_SISTER_CODES = {
    "s41586": "Nature",
    "s41591": "Nature Medicine",
    "s41588": "Nature Genetics",
    "s41587": "Nature Biotechnology",
    "s41592": "Nature Methods",
    "s41556": "Nature Cell Biology",
    "s41590": "Nature Immunology",
    "s41593": "Nature Neuroscience",
    "s41589": "Nature Chemical Biology",
    "s41594": "Nature Structural & Molecular Biology",
    "s41577": "Nature Reviews Immunology",
    "s41575": "Nature Reviews Gastroenterology & Hepatology",
    "s41573": "Nature Reviews Drug Discovery",
    "s41580": "Nature Reviews Molecular Cell Biology",
    "s41571": "Nature Reviews Clinical Oncology",
    "s41568": "Nature Reviews Cancer",
    "s41551": "Nature Biomedical Engineering",
    "s41559": "Nature Ecology & Evolution",
    "s41562": "Nature Human Behaviour",
    "s41567": "Nature Physics",
    "s41557": "Nature Chemistry",
    "s41565": "Nature Nanotechnology",
    "s41560": "Nature Energy",
    "s41561": "Nature Geoscience",
    "s41566": "Nature Photonics",
    "s41564": "Nature Microbiology",
    "s42255": "Nature Metabolism",
    "s43018": "Nature Cancer",
    "s43587": "Nature Aging",
    "s44318": "EMBO Journal (Nature-hosted)",
    "ncomms": "Nature Communications (older)",  # pre-2018 used ncomms* codes
    "nature": "Nature (legacy code)",            # very old format
    "ng.":   "Nature Genetics (legacy)",
    "ni.":   "Nature Immunology (legacy)",
    "nm.":   "Nature Medicine (legacy)",
    "nmeth": "Nature Methods (legacy)",
}

# Cell Press family — Elsevier-hosted, each journal has a code in the DOI
# under 10.1016/j.{code}.* . List the well-known ones.
CELL_PRESS_PREFIXES = (
    "10.1016/j.cell.",          # Cell
    "10.1016/j.molcel.",        # Molecular Cell
    "10.1016/j.celrep.",        # Cell Reports
    "10.1016/j.cmet.",          # Cell Metabolism
    "10.1016/j.stem.",          # Cell Stem Cell
    "10.1016/j.chom.",          # Cell Host & Microbe
    "10.1016/j.immuni.",        # Immunity
    "10.1016/j.neuron.",        # Neuron
    "10.1016/j.devcel.",        # Developmental Cell
    "10.1016/j.cub.",           # Current Biology
    "10.1016/j.ccell.",         # Cancer Cell
    "10.1016/j.xcrm.",          # Cell Reports Medicine
    "10.1016/j.xinn.",          # The Innovation
    "10.1016/j.medj.",          # Med
    "10.1016/j.xpro.",          # STAR Protocols
    "10.1016/j.cels.",          # Cell Systems
    "10.1016/j.chembiol.",      # Cell Chemical Biology
    "10.1016/j.tcb.",           # Trends in Cell Biology
    "10.1016/j.it.",            # Trends in Immunology
    "10.1016/j.tig.",           # Trends in Genetics
    "10.1016/j.tibs.",          # Trends in Biochemical Sciences
    "10.1016/j.tins.",          # Trends in Neurosciences
    "10.1016/j.tim.",           # Trends in Microbiology
    "10.1016/j.tem.",           # Trends in Endocrinology & Metabolism
    "10.1016/j.tibtech.",       # Trends in Biotechnology
)

# Science / AAAS family — uses 10.1126/{journal-slug}.* pattern.
SCIENCE_PREFIXES = (
    "10.1126/science.",         # Science
    "10.1126/sciadv.",          # Science Advances
    "10.1126/scisignal.",       # Science Signaling
    "10.1126/scitranslmed.",    # Science Translational Medicine
    "10.1126/sciimmunol.",      # Science Immunology
    "10.1126/scirobotics.",     # Science Robotics
)

# Convenience: the full CNS bundle.
CNS_PREFIXES = NATURE_PREFIXES + CELL_PRESS_PREFIXES + SCIENCE_PREFIXES


# ----------------------------------------------------------------------
# Publication-type exclusion
# ----------------------------------------------------------------------
# PubMed <PublicationType> values for items that are NOT primary research
# and should not be matched to a preprint. Reviews/perspectives/editorials
# have generic abstracts that score deceptively high against unrelated
# research preprints (SPECTER2 same-subfield similarity); corrections and
# retractions are notices, not the paper itself.
#
# NB: "Meta-Analysis" and "Systematic Review" are deliberately NOT excluded —
# medRxiv legitimately hosts those as preprints. "Letter" is also kept
# (historically a primary-research format in Nature/Science).
DEFAULT_EXCLUDED_PUB_TYPES = frozenset({
    "review",
    "comment",
    "editorial",
    "published erratum",
    "retraction of publication",
    "retracted publication",
    "expression of concern",
    "news",
    "biography",
    "historical article",
    "newspaper article",
    "address",
    "congress",
})


# ----------------------------------------------------------------------
# Preset bundles
# ----------------------------------------------------------------------
PRESETS = {
    "cns": {
        "doi_prefixes": CNS_PREFIXES,
        "description": "Cell / Nature / Science and their sister journals",
    },
    "nature": {
        "doi_prefixes": NATURE_PREFIXES,
        "description": "Nature family (Nature, Nat Med, Nat Genet, ...)",
    },
    "cell": {
        "doi_prefixes": CELL_PRESS_PREFIXES,
        "description": "Cell Press family (Cell, Mol Cell, Cell Reports, ...)",
    },
    "science": {
        "doi_prefixes": SCIENCE_PREFIXES,
        "description": "Science / AAAS family",
    },
}


# ----------------------------------------------------------------------
# Filter
# ----------------------------------------------------------------------
@dataclass
class ArticleFilter:
    """Predicate-based article filter.

    An article passes if ANY of the configured rules match. Rules:
      - doi_prefixes: article DOI starts with one of these (case-insensitive)
      - journal_substrings: article.journal contains one of these (CI)
      - journal_exact: article.journal exactly equals one of these (CI)

    If no rules are set, every article passes (no filtering).

    If `require_doi=True`, articles without a DOI are dropped regardless
    (useful because Steps 1 and 2 can't run without a DOI anyway).

    `exclude_pub_types` is applied UNCONDITIONALLY (even with no other
    rules): an article is dropped if any of its PubMed PublicationTypes is
    in the set. Pass an empty set to disable. See DEFAULT_EXCLUDED_PUB_TYPES.
    """
    doi_prefixes: Sequence[str] = field(default_factory=tuple)
    journal_substrings: Sequence[str] = field(default_factory=tuple)
    journal_exact: Sequence[str] = field(default_factory=tuple)
    require_doi: bool = False
    exclude_pub_types: Sequence[str] = DEFAULT_EXCLUDED_PUB_TYPES

    def __post_init__(self):
        self._doi_prefixes_lc = tuple(p.lower() for p in self.doi_prefixes)
        self._journal_subs_lc = tuple(s.lower() for s in self.journal_substrings)
        self._journal_exact_lc = tuple(s.lower() for s in self.journal_exact)
        self._exclude_pub_types_lc = frozenset(
            s.lower() for s in self.exclude_pub_types)

    @property
    def has_rules(self) -> bool:
        return bool(
            self._doi_prefixes_lc
            or self._journal_subs_lc
            or self._journal_exact_lc
        )

    def matches(self, art: ArticleMeta) -> bool:
        """True if the article passes the filter."""
        if self.require_doi and not art.doi:
            return False

        # Publication-type exclusion — applied regardless of other rules.
        if self._exclude_pub_types_lc and art.pub_types:
            for pt in art.pub_types:
                if pt and pt.strip().lower() in self._exclude_pub_types_lc:
                    return False

        if not self.has_rules:
            return True

        # DOI prefix
        if self._doi_prefixes_lc and art.doi:
            doi_lc = art.doi.lower()
            for p in self._doi_prefixes_lc:
                if doi_lc.startswith(p):
                    return True

        # Journal substring / exact
        if (self._journal_subs_lc or self._journal_exact_lc) and art.journal:
            j_lc = art.journal.lower()
            if j_lc in self._journal_exact_lc:
                return True
            for s in self._journal_subs_lc:
                if s in j_lc:
                    return True

        return False


def filter_articles(
    articles: Iterable[ArticleMeta],
    filt: ArticleFilter,
) -> Iterable[ArticleMeta]:
    """Yield only articles that pass the filter."""
    for art in articles:
        if filt.matches(art):
            yield art


# ----------------------------------------------------------------------
# Construct a filter from a preset name or explicit args
# ----------------------------------------------------------------------
def filter_from_args(
    preset: Optional[str] = None,
    extra_doi_prefixes: Optional[Sequence[str]] = None,
    extra_journal_substrings: Optional[Sequence[str]] = None,
    require_doi: bool = False,
    exclude_pub_types: Optional[Sequence[str]] = None,
) -> ArticleFilter:
    """Build an ArticleFilter from CLI-style arguments.

    `preset` is a key into PRESETS (e.g. 'cns'). Additional prefixes /
    substrings are unioned on top.

    `exclude_pub_types` defaults to DEFAULT_EXCLUDED_PUB_TYPES; pass an empty
    sequence to keep reviews/corrections/etc.
    """
    doi_prefixes: List[str] = []
    journal_subs: List[str] = []

    if preset:
        if preset not in PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}. Available: {list(PRESETS)}"
            )
        doi_prefixes.extend(PRESETS[preset]["doi_prefixes"])

    if extra_doi_prefixes:
        doi_prefixes.extend(extra_doi_prefixes)
    if extra_journal_substrings:
        journal_subs.extend(extra_journal_substrings)

    return ArticleFilter(
        doi_prefixes=tuple(doi_prefixes),
        journal_substrings=tuple(journal_subs),
        require_doi=require_doi,
        exclude_pub_types=(DEFAULT_EXCLUDED_PUB_TYPES
                           if exclude_pub_types is None
                           else tuple(exclude_pub_types)),
    )
