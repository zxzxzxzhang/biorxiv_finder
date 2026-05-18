"""Tests for article filtering and the --rerun-misses resume mode."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder.article_filter import (
    ArticleFilter,
    filter_from_args,
    filter_articles,
    CNS_PREFIXES,
    NATURE_PREFIXES,
    CELL_PRESS_PREFIXES,
    SCIENCE_PREFIXES,
    PRESETS,
)
from biorxiv_finder.models import ArticleMeta


def _art(pmid, doi=None, journal=""):
    return ArticleMeta(pmid=pmid, doi=doi, journal=journal,
                       title=f"Article {pmid}", abstract="")


# ---------- ArticleFilter tests ----------

def test_no_rules_passes_everything():
    f = ArticleFilter()
    assert f.matches(_art("1", doi="10.1234/x", journal="Journal of Whatever"))
    assert f.matches(_art("2", doi=None, journal=""))
    print("OK -- test_no_rules_passes_everything")


def test_pub_type_exclusion_default_on():
    # Default filter drops reviews / corrections etc. regardless of journal.
    f = ArticleFilter()
    review = ArticleMeta(pmid="1", doi="10.1038/x", title="A review",
                         pub_types=["Journal Article", "Review"])
    erratum = ArticleMeta(pmid="2", doi="10.1038/y", title="Correction",
                          pub_types=["Published Erratum"])
    research = ArticleMeta(pmid="3", doi="10.1038/z", title="A study",
                           pub_types=["Journal Article"])
    meta = ArticleMeta(pmid="4", doi="10.1038/m", title="A meta-analysis",
                       pub_types=["Journal Article", "Meta-Analysis"])
    assert not f.matches(review)
    assert not f.matches(erratum)
    assert f.matches(research)
    # Meta-analyses are kept — medRxiv hosts them as preprints.
    assert f.matches(meta)
    print("OK -- test_pub_type_exclusion_default_on")


def test_pub_type_exclusion_can_be_disabled():
    f = ArticleFilter(exclude_pub_types=())
    review = ArticleMeta(pmid="1", doi="10.1038/x", title="A review",
                         pub_types=["Review"])
    assert f.matches(review)
    print("OK -- test_pub_type_exclusion_can_be_disabled")


def test_doi_prefix_filter_nature():
    f = ArticleFilter(doi_prefixes=NATURE_PREFIXES)
    # Nature paper
    assert f.matches(_art("1", doi="10.1038/s41586-024-12345-6"))
    # Nature Medicine
    assert f.matches(_art("2", doi="10.1038/s41591-024-99999-9"))
    # Cell Press — should NOT pass nature-only filter
    assert not f.matches(_art("3", doi="10.1016/j.cell.2024.01.001"))
    # Random journal
    assert not f.matches(_art("4", doi="10.1080/wastewater.2022.001"))
    print("OK -- test_doi_prefix_filter_nature")


def test_cell_press_prefix_filter():
    f = ArticleFilter(doi_prefixes=CELL_PRESS_PREFIXES)
    assert f.matches(_art("1", doi="10.1016/j.cell.2024.01.001"))
    assert f.matches(_art("2", doi="10.1016/j.molcel.2024.05.012"))
    assert f.matches(_art("3", doi="10.1016/j.celrep.2024.114567"))
    # Elsevier non-Cell-Press
    assert not f.matches(_art("4", doi="10.1016/j.foodchem.2024.143456"))
    print("OK -- test_cell_press_prefix_filter")


def test_science_prefix_filter():
    f = ArticleFilter(doi_prefixes=SCIENCE_PREFIXES)
    assert f.matches(_art("1", doi="10.1126/science.abc1234"))
    assert f.matches(_art("2", doi="10.1126/sciadv.abc1234"))
    assert f.matches(_art("3", doi="10.1126/scitranslmed.abc1234"))
    # Not Science family
    assert not f.matches(_art("4", doi="10.1126/some.weird.code"))
    print("OK -- test_science_prefix_filter")


def test_cns_combined_filter():
    f = ArticleFilter(doi_prefixes=CNS_PREFIXES)
    # All three families
    assert f.matches(_art("1", doi="10.1038/s41586-2024-1"))
    assert f.matches(_art("2", doi="10.1016/j.cell.2024.01.001"))
    assert f.matches(_art("3", doi="10.1126/science.abc"))
    # Not in any
    assert not f.matches(_art("4", doi="10.1080/x"))
    print("OK -- test_cns_combined_filter")


def test_doi_prefix_case_insensitive():
    f = ArticleFilter(doi_prefixes=("10.1038/",))
    # Uppercase DOI
    assert f.matches(_art("1", doi="10.1038/S41586-024-12345"))
    assert f.matches(_art("2", doi="10.1038/s41586-024-12345"))
    print("OK -- test_doi_prefix_case_insensitive")


def test_journal_substring_filter():
    f = ArticleFilter(journal_substrings=("Nature",))
    assert f.matches(_art("1", journal="Nature"))
    assert f.matches(_art("2", journal="Nature Medicine"))
    assert f.matches(_art("3", journal="Nature reviews. Cancer"))
    # Not matching
    assert not f.matches(_art("4", journal="Cell"))
    assert not f.matches(_art("5", journal=""))
    print("OK -- test_journal_substring_filter")


def test_journal_exact_filter():
    f = ArticleFilter(journal_exact=("Cell", "Science"))
    assert f.matches(_art("1", journal="Cell"))
    assert f.matches(_art("2", journal="Science"))
    assert f.matches(_art("3", journal="cell"))  # CI
    # Substring of allowed name shouldn't match exact filter
    assert not f.matches(_art("4", journal="Cell Reports"))
    print("OK -- test_journal_exact_filter")


def test_require_doi():
    f = ArticleFilter(doi_prefixes=("10.1038/",), require_doi=True)
    assert f.matches(_art("1", doi="10.1038/x"))
    assert not f.matches(_art("2", doi=None))  # no DOI → drop
    # Even without prefix rules, require_doi alone drops no-DOI articles
    f2 = ArticleFilter(require_doi=True)
    assert f2.matches(_art("3", doi="10.1234/x"))
    assert not f2.matches(_art("4", doi=None))
    print("OK -- test_require_doi")


def test_any_rule_matches_passes():
    """If either DOI prefix OR journal substring matches, article passes."""
    f = ArticleFilter(
        doi_prefixes=("10.1038/",),
        journal_substrings=("Cell",),
    )
    # Match via DOI
    assert f.matches(_art("1", doi="10.1038/x", journal="Random Journal"))
    # Match via journal name
    assert f.matches(_art("2", doi="10.1234/x", journal="Cell Reports"))
    # Match both
    assert f.matches(_art("3", doi="10.1038/x", journal="Cell"))
    # Match neither
    assert not f.matches(_art("4", doi="10.1234/x", journal="Random Journal"))
    print("OK -- test_any_rule_matches_passes")


def test_filter_from_args_cns_preset():
    f = filter_from_args(preset="cns")
    assert f.matches(_art("1", doi="10.1038/s41586-x"))
    assert f.matches(_art("2", doi="10.1016/j.cell.x"))
    assert f.matches(_art("3", doi="10.1126/science.x"))
    assert not f.matches(_art("4", doi="10.1080/foo"))
    print("OK -- test_filter_from_args_cns_preset")


def test_filter_from_args_unknown_preset_raises():
    try:
        filter_from_args(preset="nonexistent")
    except ValueError as e:
        assert "nonexistent" in str(e)
        print("OK -- test_filter_from_args_unknown_preset_raises")
        return
    raise AssertionError("should have raised ValueError")


def test_filter_from_args_preset_plus_extra():
    """Preset + extra prefixes should both be active."""
    f = filter_from_args(
        preset="nature",
        extra_doi_prefixes=("10.7554/eLife.",),
    )
    assert f.matches(_art("1", doi="10.1038/s41586-x"))
    assert f.matches(_art("2", doi="10.7554/eLife.12345"))
    assert not f.matches(_art("3", doi="10.1016/j.cell.x"))
    print("OK -- test_filter_from_args_preset_plus_extra")


def test_filter_articles_iterator():
    articles = [
        _art("1", doi="10.1038/x"),
        _art("2", doi="10.1080/x"),
        _art("3", doi="10.1016/j.cell.x"),
        _art("4", doi=None),
    ]
    f = ArticleFilter(doi_prefixes=CNS_PREFIXES)
    kept = list(filter_articles(articles, f))
    assert [a.pmid for a in kept] == ["1", "3"]
    print("OK -- test_filter_articles_iterator")


# ---------- CLI integration tests for rerun-misses ----------

def test_cli_rerun_misses_keeps_found_drops_misses():
    """When --resume --rerun-misses is used, the jsonl should be rewritten
    to contain only found rows, and miss PMIDs should be re-processed."""
    from biorxiv_finder import cli
    from unittest.mock import patch
    from biorxiv_finder.models import MatchResult

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out_path = tmp / "results.jsonl"
        summary_path = tmp / "summary.csv"
        cache_dir = tmp / "cache"

        # Seed jsonl with 2 found + 2 miss from a "previous run"
        with out_path.open("w") as f:
            f.write(json.dumps({"pmid": "1", "found": True,
                                "input_doi": "10.1038/x", "input_title": "Found A",
                                "biorxiv_doi": "10.1101/x", "server": "biorxiv",
                                "matched_via": "biorxiv_pubs",
                                "confidence": "high", "elapsed_sec": 0.1,
                                "errors": [], "details": {}}) + "\n")
            f.write(json.dumps({"pmid": "2", "found": False,
                                "input_doi": "10.1234/x", "input_title": "Miss A",
                                "biorxiv_doi": None, "server": None,
                                "matched_via": None,
                                "confidence": "n/a", "elapsed_sec": 0.5,
                                "errors": [], "details": {}}) + "\n")
            f.write(json.dumps({"pmid": "3", "found": True,
                                "input_doi": "10.1126/x", "input_title": "Found B",
                                "biorxiv_doi": "10.1101/y", "server": "biorxiv",
                                "matched_via": "crossref",
                                "confidence": "high", "elapsed_sec": 0.2,
                                "errors": [], "details": {}}) + "\n")
            f.write(json.dumps({"pmid": "4", "found": False,
                                "input_doi": "10.1234/y", "input_title": "Miss B",
                                "biorxiv_doi": None, "server": None,
                                "matched_via": None,
                                "confidence": "n/a", "elapsed_sec": 0.4,
                                "errors": [], "details": {}}) + "\n")

        # Tiny XML input with the same 4 PMIDs (so all 4 get streamed)
        xml_path = tmp / "input.xml"
        articles_xml = "\n".join(f"""
  <PubmedArticle><MedlineCitation><PMID>{pid}</PMID>
    <Article>
      <Journal><Title>J</Title>
        <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
      </Journal>
      <ArticleTitle>Article {pid}</ArticleTitle>
      <ELocationID EIdType="doi">10.1234/article-{pid}</ELocationID>
      <Abstract><AbstractText>A</AbstractText></Abstract>
      <AuthorList><Author><LastName>X</LastName></Author></AuthorList>
    </Article></MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="pubmed">{pid}</ArticleId>
      <ArticleId IdType="doi">10.1234/article-{pid}</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>""" for pid in ("1", "2", "3", "4"))
        xml_path.write_text(f"<?xml version='1.0'?><PubmedArticleSet>{articles_xml}</PubmedArticleSet>")

        # Mock the pipeline so we don't make real HTTP calls
        processed_pmids = []
        def fake_pipeline(art, cache=None, **kwargs):
            processed_pmids.append(art.pmid)
            return MatchResult(pmid=art.pmid, input_doi=art.doi,
                               input_title=art.title, found=False)

        with patch.object(cli, "find_biorxiv_for_article", side_effect=fake_pipeline):
            rc = cli.main([str(xml_path),
                           "--out", str(out_path),
                           "--summary", str(summary_path),
                           "--cache-dir", str(cache_dir),
                           "--rate", "100",
                           "--resume",
                           "--rerun-misses",
                           "--quiet"])

        assert rc == 0
        # Only PMIDs 2 and 4 (the previous misses) should have been processed
        assert sorted(processed_pmids) == ["2", "4"], \
            f"Expected to reprocess only misses [2,4], got {processed_pmids}"

        # The jsonl should now contain: original found rows (1, 3) +
        # newly-processed results for 2 and 4 (still miss in our mock).
        with out_path.open("r") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        pmids = [r["pmid"] for r in rows]
        # Found PMIDs should still appear; missed ones should re-appear once
        assert "1" in pmids and "3" in pmids
        # PMIDs 2 and 4 are re-processed; the count of each in jsonl
        # should be exactly 1 (not 2 — the old miss row was removed).
        assert pmids.count("2") == 1, f"PMID 2 should appear once, got {pmids.count('2')}"
        assert pmids.count("4") == 1, f"PMID 4 should appear once, got {pmids.count('4')}"

    print("OK -- test_cli_rerun_misses_keeps_found_drops_misses")


def test_cli_journal_preset_filters_articles():
    """--journal-preset cns should filter the article stream."""
    from biorxiv_finder import cli
    from unittest.mock import patch
    from biorxiv_finder.models import MatchResult

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out_path = tmp / "results.jsonl"
        summary_path = tmp / "summary.csv"
        cache_dir = tmp / "cache"
        xml_path = tmp / "input.xml"

        # 3 articles: one Nature, one random, one Cell
        articles_xml = """
  <PubmedArticle><MedlineCitation><PMID>1</PMID>
    <Article>
      <Journal><Title>Nature</Title>
        <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
      </Journal>
      <ArticleTitle>Nature article</ArticleTitle>
      <ELocationID EIdType="doi">10.1038/s41586-024-99999-9</ELocationID>
      <Abstract><AbstractText>A</AbstractText></Abstract>
      <AuthorList><Author><LastName>X</LastName></Author></AuthorList>
    </Article></MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="pubmed">1</ArticleId>
      <ArticleId IdType="doi">10.1038/s41586-024-99999-9</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>
  <PubmedArticle><MedlineCitation><PMID>2</PMID>
    <Article>
      <Journal><Title>Wastewater Engineering</Title>
        <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
      </Journal>
      <ArticleTitle>Random article</ArticleTitle>
      <ELocationID EIdType="doi">10.1080/something.2024.001</ELocationID>
      <Abstract><AbstractText>A</AbstractText></Abstract>
      <AuthorList><Author><LastName>Y</LastName></Author></AuthorList>
    </Article></MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="pubmed">2</ArticleId>
      <ArticleId IdType="doi">10.1080/something.2024.001</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>
  <PubmedArticle><MedlineCitation><PMID>3</PMID>
    <Article>
      <Journal><Title>Cell</Title>
        <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
      </Journal>
      <ArticleTitle>Cell article</ArticleTitle>
      <ELocationID EIdType="doi">10.1016/j.cell.2024.01.001</ELocationID>
      <Abstract><AbstractText>A</AbstractText></Abstract>
      <AuthorList><Author><LastName>Z</LastName></Author></AuthorList>
    </Article></MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="pubmed">3</ArticleId>
      <ArticleId IdType="doi">10.1016/j.cell.2024.01.001</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>"""
        xml_path.write_text(f"<?xml version='1.0'?><PubmedArticleSet>{articles_xml}</PubmedArticleSet>")

        processed = []
        def fake_pipeline(art, cache=None, **kwargs):
            processed.append(art.pmid)
            return MatchResult(pmid=art.pmid, input_doi=art.doi,
                               input_title=art.title, found=False)

        with patch.object(cli, "find_biorxiv_for_article", side_effect=fake_pipeline):
            rc = cli.main([str(xml_path),
                           "--out", str(out_path),
                           "--summary", str(summary_path),
                           "--cache-dir", str(cache_dir),
                           "--rate", "100",
                           "--journal-preset", "cns",
                           "--quiet"])
        assert rc == 0
        # PMID 2 (wastewater, 10.1080/*) should be filtered out
        assert sorted(processed) == ["1", "3"], \
            f"CNS preset should keep only PMIDs 1 and 3, got {processed}"
    print("OK -- test_cli_journal_preset_filters_articles")


if __name__ == "__main__":
    test_no_rules_passes_everything()
    test_pub_type_exclusion_default_on()
    test_pub_type_exclusion_can_be_disabled()
    test_doi_prefix_filter_nature()
    test_cell_press_prefix_filter()
    test_science_prefix_filter()
    test_cns_combined_filter()
    test_doi_prefix_case_insensitive()
    test_journal_substring_filter()
    test_journal_exact_filter()
    test_require_doi()
    test_any_rule_matches_passes()
    test_filter_from_args_cns_preset()
    test_filter_from_args_unknown_preset_raises()
    test_filter_from_args_preset_plus_extra()
    test_filter_articles_iterator()
    test_cli_rerun_misses_keeps_found_drops_misses()
    test_cli_journal_preset_filters_articles()
    print("\nAll filter & rerun-misses tests passed.")
