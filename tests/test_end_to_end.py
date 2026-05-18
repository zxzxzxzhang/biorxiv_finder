"""End-to-end test: feed a sample XML through the CLI with mocked HTTP layer.

Verifies:
- CLI handles directory input
- JSONL output is written correctly
- summary CSV is written
- resume mode skips already-processed PMIDs
"""

import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biorxiv_finder import pipeline
from biorxiv_finder.cli import main
from biorxiv_finder.models import StepResult


# Two distinct articles in one XML file
SAMPLE_XML = r"""<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Owner="NLM">
      <PMID Version="1">11111111</PMID>
      <Article PubModel="Print">
        <Journal>
          <JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>
          <Title>Test Journal A</Title>
        </Journal>
        <ArticleTitle>Article one with bioRxiv match</ArticleTitle>
        <ELocationID EIdType="doi">10.1000/aaa</ELocationID>
        <Abstract><AbstractText>Abstract one.</AbstractText></Abstract>
        <AuthorList><Author><LastName>Foo</LastName><Initials>F</Initials></Author></AuthorList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="pubmed">11111111</ArticleId>
        <ArticleId IdType="doi">10.1000/aaa</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation Owner="NLM">
      <PMID Version="1">22222222</PMID>
      <Article PubModel="Print">
        <Journal>
          <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
          <Title>Test Journal B</Title>
        </Journal>
        <ArticleTitle>Article two with no preprint</ArticleTitle>
        <ELocationID EIdType="doi">10.1000/bbb</ELocationID>
        <Abstract><AbstractText>Abstract two.</AbstractText></Abstract>
        <AuthorList><Author><LastName>Bar</LastName><Initials>B</Initials></Author></AuthorList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="pubmed">22222222</ArticleId>
        <ArticleId IdType="doi">10.1000/bbb</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Set up input dir with two XML files (one regular, one gzipped)
        in_dir = tmp / "input"
        in_dir.mkdir()
        (in_dir / "sample.xml").write_text(SAMPLE_XML, encoding="utf-8")

        # Also write a gzipped version with different PMIDs to test gz support
        import gzip
        SAMPLE_XML_GZ = SAMPLE_XML.replace("11111111", "33333333").replace("22222222", "44444444")
        with gzip.open(in_dir / "sample2.xml.gz", "wb") as f:
            f.write(SAMPLE_XML_GZ.encode("utf-8"))

        out_jsonl = tmp / "out.jsonl"
        out_csv = tmp / "summary.csv"
        cache_dir = tmp / "cache"

        def step1_side_effect(doi, **kwargs):
            """Return a hit for DOIs ending in 'aaa', miss otherwise."""
            if doi and doi.endswith("aaa"):
                return StepResult(
                    step_name="biorxiv_pubs", tried=True, found=True,
                    biorxiv_doi=f"10.1101/preprint-for-{doi[-3:]}",
                    server="biorxiv",
                )
            return StepResult(step_name="biorxiv_pubs", tried=True, found=False)

        def step2_side_effect(doi, **kwargs):
            return StepResult(step_name="crossref", tried=True, found=False)

        def step3_side_effect(pmid, **kwargs):
            return StepResult(step_name="europepmc", tried=True, found=False)

        with patch.object(pipeline, "query_biorxiv_pubs", side_effect=step1_side_effect), \
             patch.object(pipeline, "query_crossref", side_effect=step2_side_effect), \
             patch.object(pipeline, "query_europe_pmc", side_effect=step3_side_effect):
            rc = main([
                str(in_dir),
                "--out", str(out_jsonl),
                "--summary", str(out_csv),
                "--cache-dir", str(cache_dir),
                "--rate", "100",
                "--no-embedding",
            ])
        assert rc == 0, f"CLI returned {rc}"

        # Verify JSONL
        lines = out_jsonl.read_text().strip().split("\n")
        assert len(lines) == 4, f"expected 4 lines, got {len(lines)}"
        records = [json.loads(l) for l in lines]
        pmids = {r["pmid"] for r in records}
        assert pmids == {"11111111", "22222222", "33333333", "44444444"}

        # Which were "found"?
        found = {r["pmid"] for r in records if r["found"]}
        # DOIs ending in 'aaa' were 11111111 and 33333333
        assert found == {"11111111", "33333333"}, f"found = {found}"

        for r in records:
            if r["pmid"] in ("11111111", "33333333"):
                assert r["matched_via"] == "biorxiv_pubs"
                assert r["biorxiv_doi"] == "10.1101/preprint-for-aaa"
            else:
                assert r["matched_via"] is None
                assert r["biorxiv_doi"] is None

        # Verify CSV
        with out_csv.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 4
        # Map by pmid
        by_pmid = {r["pmid"]: r for r in rows}
        assert by_pmid["11111111"]["found"] == "1"
        assert by_pmid["22222222"]["found"] == "0"
        assert by_pmid["11111111"]["biorxiv_doi"] == "10.1101/preprint-for-aaa"

        print("OK -- test_end_to_end")
        print(f"  records: {len(records)} found: {len(found)}")
        print(f"  found PMIDs: {found}")

        # --- Test resume: re-run should not duplicate ---
        with patch.object(pipeline, "query_biorxiv_pubs", side_effect=step1_side_effect), \
             patch.object(pipeline, "query_crossref", side_effect=step2_side_effect), \
             patch.object(pipeline, "query_europe_pmc", side_effect=step3_side_effect):
            rc = main([
                str(in_dir),
                "--out", str(out_jsonl),
                "--summary", str(out_csv),
                "--cache-dir", str(cache_dir),
                "--rate", "100",
                "--no-embedding",
                "--resume",
            ])
        assert rc == 0
        lines2 = out_jsonl.read_text().strip().split("\n")
        # Should still be 4 — resume skipped all 4
        assert len(lines2) == 4, f"resume should not duplicate, got {len(lines2)} lines"
        print("OK -- resume skipped existing PMIDs")


if __name__ == "__main__":
    test_end_to_end()
    print("\nAll E2E tests passed.")
