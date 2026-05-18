"""Parse PubMed XML files (single-record or PubmedArticleSet, .xml or .xml.gz).

Step 0 of the pipeline: extract a uniform ArticleMeta from each PMID record.
"""

from __future__ import annotations
import gzip
import logging
import re
from pathlib import Path
from typing import Iterator, Optional, List
import xml.etree.ElementTree as ET

from .models import ArticleMeta, Author


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------
# File I/O
# --------------------------------------------------------------------
def _open_xml(path: Path):
    """Open .xml or .xml.gz transparently. Returns a file-like object in binary."""
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def iter_xml_files(input_path: str | Path) -> Iterator[Path]:
    """Yield all .xml / .xml.gz files under input_path (recursive if dir)."""
    p = Path(input_path)
    if p.is_file():
        if p.suffix in (".xml",) or p.name.endswith(".xml.gz"):
            yield p
        else:
            logger.warning("Skipping unrecognized file: %s", p)
        return
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.is_file() and (child.suffix == ".xml" or child.name.endswith(".xml.gz")):
                yield child
        return
    raise FileNotFoundError(f"Path not found: {p}")


# --------------------------------------------------------------------
# XML record parsing
# --------------------------------------------------------------------
def _text(el: Optional[ET.Element]) -> str:
    """Get joined text (including children) from an element, stripped."""
    if el is None:
        return ""
    # itertext flattens nested <b>, <i>, etc.
    txt = "".join(el.itertext())
    return re.sub(r"\s+", " ", txt).strip()


def _first(parent: ET.Element, xpath: str) -> Optional[ET.Element]:
    return parent.find(xpath)


def _parse_authors(article_el: ET.Element) -> List[Author]:
    out: List[Author] = []
    for a in article_el.findall(".//AuthorList/Author"):
        last = _text(a.find("LastName"))
        fore = _text(a.find("ForeName"))
        initials = _text(a.find("Initials"))
        if not (last or fore):
            # Some entries are CollectiveName only — skip
            continue
        affs = [_text(af) for af in a.findall(".//AffiliationInfo/Affiliation") if _text(af)]
        out.append(Author(last_name=last, fore_name=fore, initials=initials, affiliations=affs))
    return out


def _parse_abstract(article_el: ET.Element) -> str:
    """Reconstruct abstract; structured abstracts have multiple <AbstractText> with @Label."""
    abst_el = article_el.find(".//Abstract")
    if abst_el is None:
        return ""
    parts: List[str] = []
    for at in abst_el.findall("AbstractText"):
        label = at.get("Label") or ""
        text = _text(at)
        if not text:
            continue
        if label:
            parts.append(f"{label}: {text}")
        else:
            parts.append(text)
    return " ".join(parts).strip()


def _parse_doi(article_el: ET.Element, pubmed_data_el: Optional[ET.Element]) -> Optional[str]:
    """DOI can live in two places: <ELocationID EIdType="doi"> or <ArticleId IdType="doi">."""
    # Place 1: ELocationID in Article
    for elo in article_el.findall(".//ELocationID"):
        if (elo.get("EIdType") or "").lower() == "doi":
            v = _text(elo)
            if v:
                return v.strip()
    # Place 2: ArticleId in PubmedData
    if pubmed_data_el is not None:
        for aid in pubmed_data_el.findall(".//ArticleIdList/ArticleId"):
            if (aid.get("IdType") or "").lower() == "doi":
                v = _text(aid)
                if v:
                    return v.strip()
    return None


def _parse_pmcid(pubmed_data_el: Optional[ET.Element]) -> Optional[str]:
    if pubmed_data_el is None:
        return None
    for aid in pubmed_data_el.findall(".//ArticleIdList/ArticleId"):
        if (aid.get("IdType") or "").lower() in ("pmc", "pmcid"):
            v = _text(aid)
            if v:
                v = v.strip()
                if not v.upper().startswith("PMC"):
                    v = f"PMC{v}"
                return v
    return None


def _parse_year(article_el: ET.Element) -> Optional[int]:
    # Try ArticleDate first
    for d in article_el.findall(".//ArticleDate"):
        y = _text(d.find("Year"))
        if y.isdigit():
            return int(y)
    # Fall back to JournalIssue PubDate
    pd = article_el.find(".//Journal/JournalIssue/PubDate")
    if pd is not None:
        y = _text(pd.find("Year"))
        if y.isdigit():
            return int(y)
        # MedlineDate like "2024 Mar-Apr"
        ml = _text(pd.find("MedlineDate"))
        if ml:
            m = re.search(r"\b(19|20)\d{2}\b", ml)
            if m:
                return int(m.group(0))
    return None


def _parse_pub_date(article_el: ET.Element) -> str:
    parts: List[str] = []
    pd = article_el.find(".//Journal/JournalIssue/PubDate")
    if pd is not None:
        for tag in ("Year", "Month", "Day"):
            t = _text(pd.find(tag))
            if t:
                parts.append(t)
        if not parts:
            ml = _text(pd.find("MedlineDate"))
            if ml:
                return ml
    return " ".join(parts)


def _parse_journal(article_el: ET.Element) -> str:
    j = article_el.find(".//Journal")
    if j is None:
        return ""
    title = _text(j.find("Title"))
    if title:
        return title
    return _text(j.find("ISOAbbreviation"))


def _parse_mesh(mc_el: ET.Element) -> List[str]:
    """MedlineCitation/MeshHeadingList → list of DescriptorName texts."""
    return [
        _text(m.find("DescriptorName"))
        for m in mc_el.findall(".//MeshHeadingList/MeshHeading")
        if _text(m.find("DescriptorName"))
    ]


def _parse_keywords(mc_el: ET.Element) -> List[str]:
    return [
        _text(k)
        for k in mc_el.findall(".//KeywordList/Keyword")
        if _text(k)
    ]


def _parse_pub_types(article_el: ET.Element) -> List[str]:
    return [
        _text(t)
        for t in article_el.findall(".//PublicationTypeList/PublicationType")
        if _text(t)
    ]


def parse_pubmed_article(el: ET.Element, source_path: str = "") -> Optional[ArticleMeta]:
    """Parse one <PubmedArticle> element into ArticleMeta. Returns None if no PMID."""
    pmid_el = el.find(".//MedlineCitation/PMID") or el.find(".//PMID")
    pmid = _text(pmid_el)
    if not pmid:
        return None

    article_el = el.find(".//MedlineCitation/Article") or el.find(".//Article")
    if article_el is None:
        # Bare PubmedArticle without Article shouldn't happen, but be defensive.
        return ArticleMeta(pmid=pmid, source_xml_path=source_path)

    pubmed_data_el = el.find(".//PubmedData")
    mc_el = el.find(".//MedlineCitation") or el  # MeSH lives in MedlineCitation

    return ArticleMeta(
        pmid=pmid,
        doi=_parse_doi(article_el, pubmed_data_el),
        pmcid=_parse_pmcid(pubmed_data_el),
        title=_text(article_el.find(".//ArticleTitle")),
        abstract=_parse_abstract(article_el),
        authors=_parse_authors(article_el),
        journal=_parse_journal(article_el),
        year=_parse_year(article_el),
        pub_date=_parse_pub_date(article_el),
        mesh_terms=_parse_mesh(mc_el),
        keywords=_parse_keywords(mc_el),
        pub_types=_parse_pub_types(article_el),
        source_xml_path=source_path,
    )


def iter_articles_from_file(path: Path) -> Iterator[ArticleMeta]:
    """Yield ArticleMeta from a single .xml or .xml.gz file.

    Uses iterparse so very large files (many articles) don't blow memory.
    """
    src = str(path)
    try:
        with _open_xml(path) as f:
            # iterparse is great for big <PubmedArticleSet>
            context = ET.iterparse(f, events=("end",))
            for event, elem in context:
                # Match both wrapped (in PubmedArticleSet) and unwrapped <PubmedArticle>
                if elem.tag == "PubmedArticle":
                    try:
                        meta = parse_pubmed_article(elem, source_path=src)
                        if meta:
                            yield meta
                    except Exception as e:
                        logger.exception("Failed to parse one PubmedArticle in %s: %s", src, e)
                    finally:
                        elem.clear()
    except ET.ParseError as e:
        logger.error("XML parse error in %s: %s", src, e)
    except OSError as e:
        logger.error("Cannot open %s: %s", src, e)


def iter_articles(input_path: str | Path) -> Iterator[ArticleMeta]:
    """Top-level: yield ArticleMeta from a file or directory."""
    for f in iter_xml_files(input_path):
        yield from iter_articles_from_file(f)
