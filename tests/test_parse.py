"""Offline test: verify XML parsing against the user-supplied sample.

Run: python tests/test_parse.py
"""

import os
import sys
import tempfile
from pathlib import Path

# Make sure we can import the package when running from project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biorxiv_finder.parse_pubmed_xml import iter_articles_from_file


SAMPLE_XML = r"""<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" IndexingMethod="Automated" Owner="NLM">
      <PMID Version="1">39038203</PMID>
      <DateCompleted><Year>2026</Year><Month>02</Month><Day>07</Day></DateCompleted>
      <Article PubModel="Print-Electronic">
        <Journal>
          <ISSN IssnType="Electronic">1555-9823</ISSN>
          <JournalIssue CitedMedium="Internet">
            <Volume>92</Volume><Issue>3</Issue>
            <PubDate><Year>2026</Year><Month>Mar</Month></PubDate>
          </JournalIssue>
          <Title>The American surgeon</Title>
          <ISOAbbreviation>Am Surg</ISOAbbreviation>
        </Journal>
        <ArticleTitle>Protocolized Gastrointestinal Fistula Management is Superior to Historic Data.</ArticleTitle>
        <Pagination><MedlinePgn>716-721</MedlinePgn></Pagination>
        <ELocationID EIdType="doi" ValidYN="Y">10.1177/00031348241265353</ELocationID>
        <Abstract>
          <AbstractText><b>Background:</b> Enterocutaneous fistula (ECF) management remains complex. <b>Methods:</b> Charts were queried. <b>Results:</b> 31 patients underwent prehab. <b>Conclusions:</b> Our study showed promising data.</AbstractText>
        </Abstract>
        <AuthorList CompleteYN="Y">
          <Author ValidYN="Y">
            <LastName>Moore</LastName><ForeName>Lucie</ForeName><Initials>L</Initials>
            <AffiliationInfo><Affiliation>University of Florida College of Medicine, Gainesville, FL, USA.</Affiliation></AffiliationInfo>
          </Author>
          <Author ValidYN="Y">
            <LastName>Entelisano</LastName><ForeName>Trina</ForeName><Initials>T</Initials>
          </Author>
          <Author ValidYN="Y">
            <LastName>Rosenthal</LastName><ForeName>Martin</ForeName><Initials>M</Initials>
          </Author>
        </AuthorList>
        <Language>eng</Language>
        <PublicationTypeList>
          <PublicationType UI="D016428">Journal Article</PublicationType>
        </PublicationTypeList>
        <ArticleDate DateType="Electronic"><Year>2024</Year><Month>07</Month><Day>22</Day></ArticleDate>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName UI="D006801" MajorTopicYN="N">Humans</DescriptorName></MeshHeading>
        <MeshHeading>
          <DescriptorName UI="D007412" MajorTopicYN="Y">Intestinal Fistula</DescriptorName>
          <QualifierName UI="Q000601" MajorTopicYN="N">surgery</QualifierName>
        </MeshHeading>
      </MeshHeadingList>
      <KeywordList Owner="NOTNLM">
        <Keyword MajorTopicYN="N">critical care</Keyword>
        <Keyword MajorTopicYN="N">enterocutaneous fistula</Keyword>
      </KeywordList>
    </MedlineCitation>
    <PubmedData>
      <PublicationStatus>ppublish</PublicationStatus>
      <ArticleIdList>
        <ArticleId IdType="pubmed">39038203</ArticleId>
        <ArticleId IdType="doi">10.1177/00031348241265353</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_sample():
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
        f.write(SAMPLE_XML)
        path = Path(f.name)

    try:
        articles = list(iter_articles_from_file(path))
        assert len(articles) == 1, f"expected 1 article, got {len(articles)}"
        a = articles[0]

        # PMID
        assert a.pmid == "39038203", f"pmid = {a.pmid!r}"

        # DOI (from ELocationID or ArticleIdList)
        assert a.doi == "10.1177/00031348241265353", f"doi = {a.doi!r}"

        # Title (no internal tags)
        assert a.title.startswith("Protocolized Gastrointestinal Fistula"), a.title

        # Abstract: structured, should join labeled segments
        assert "Background:" in a.abstract
        assert "Methods:" in a.abstract
        assert "Results:" in a.abstract
        assert "Conclusions:" in a.abstract
        assert "ECF" in a.abstract  # confirms <b> tags were stripped

        # Authors
        assert len(a.authors) == 3
        assert a.authors[0].last_name == "Moore"
        assert a.authors[0].initials == "L"
        # Affiliations on first author
        assert any("University of Florida" in af for af in a.authors[0].affiliations)

        # Journal
        assert a.journal == "The American surgeon"

        # Year: ArticleDate takes precedence (2024) over PubDate (2026)
        assert a.year == 2024, f"year = {a.year!r}"

        # MeSH
        assert "Humans" in a.mesh_terms
        assert "Intestinal Fistula" in a.mesh_terms

        # Keywords
        assert "critical care" in a.keywords
        assert "enterocutaneous fistula" in a.keywords

        # Publication types
        assert "Journal Article" in a.pub_types

        print("OK -- test_parse_sample passed")
        print(f"  pmid     = {a.pmid}")
        print(f"  doi      = {a.doi}")
        print(f"  title    = {a.title[:80]}...")
        print(f"  year     = {a.year}")
        print(f"  authors  = {len(a.authors)}")
        print(f"  abstract = {a.abstract[:120]}...")
        print(f"  mesh     = {a.mesh_terms}")
        print(f"  keywords = {a.keywords}")

    finally:
        os.unlink(path)


def test_parse_gz():
    """Verify .xml.gz files work too."""
    import gzip
    with tempfile.NamedTemporaryFile("wb", suffix=".xml.gz", delete=False) as f:
        path = Path(f.name)
    with gzip.open(path, "wb") as gz:
        gz.write(SAMPLE_XML.encode("utf-8"))

    try:
        articles = list(iter_articles_from_file(path))
        assert len(articles) == 1
        assert articles[0].pmid == "39038203"
        print("OK -- test_parse_gz passed")
    finally:
        os.unlink(path)


if __name__ == "__main__":
    test_parse_sample()
    test_parse_gz()
    print("\nAll offline tests passed.")
