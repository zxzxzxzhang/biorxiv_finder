"""biorxiv_finder: locate bioRxiv/medRxiv preprints for PubMed articles."""

from .models import ArticleMeta, Author, MatchResult, StepResult
from .parse_pubmed_xml import iter_articles, iter_articles_from_file, parse_pubmed_article
from .pipeline import find_biorxiv_for_article
from .step1_biorxiv_pubs import query_biorxiv_pubs
from .step2_crossref import query_crossref
from .step3_europepmc import query_europe_pmc
from .step4_title_match import query_title_match
from .step5_pmc_fulltext import query_pmc_fulltext
from .step6_local_index import query_local_index
from .server_detection import (
    detect_server,
    is_biorxiv_or_medrxiv_doi,
    guess_server_from_doi,
)
from .cache import FileCache, CACHE_SCHEMA_VERSION
from .http_utils import configure_rate

__all__ = [
    "ArticleMeta",
    "Author",
    "MatchResult",
    "StepResult",
    "iter_articles",
    "iter_articles_from_file",
    "parse_pubmed_article",
    "find_biorxiv_for_article",
    "query_biorxiv_pubs",
    "query_crossref",
    "query_europe_pmc",
    "query_title_match",
    "query_pmc_fulltext",
    "query_local_index",
    "detect_server",
    "is_biorxiv_or_medrxiv_doi",
    "guess_server_from_doi",
    "FileCache",
    "CACHE_SCHEMA_VERSION",
    "configure_rate",
]
