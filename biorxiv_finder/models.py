"""Data models for biorxiv_finder."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any


@dataclass
class Author:
    """One author parsed from PubMed XML."""
    last_name: str = ""
    fore_name: str = ""
    initials: str = ""
    affiliations: List[str] = field(default_factory=list)

    def display(self) -> str:
        if self.last_name and self.initials:
            return f"{self.last_name} {self.initials}"
        return self.last_name or self.fore_name or ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ArticleMeta:
    """Step 0 output: unified metadata extracted from a local PubMed XML record."""
    pmid: str
    doi: Optional[str] = None
    pmcid: Optional[str] = None
    title: str = ""
    abstract: str = ""
    authors: List[Author] = field(default_factory=list)
    journal: str = ""
    year: Optional[int] = None
    pub_date: str = ""
    mesh_terms: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    pub_types: List[str] = field(default_factory=list)
    source_xml_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class StepResult:
    """Outcome of a single pipeline step (1 through 5)."""
    step_name: str
    tried: bool = False
    found: bool = False
    biorxiv_doi: Optional[str] = None
    server: Optional[str] = None  # "biorxiv" or "medrxiv"
    raw: Optional[Dict[str, Any]] = None  # API response for debugging
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MatchResult:
    """Final per-PMID result after running the 5-step pipeline."""
    pmid: str
    input_doi: Optional[str]
    input_title: str
    found: bool = False
    biorxiv_doi: Optional[str] = None
    server: Optional[str] = None
    matched_via: Optional[str] = None  # which step succeeded
    confidence: str = "n/a"            # "high" / "medium" / "n/a"
    details: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
