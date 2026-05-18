"""Tests for the compensatory match decision (biorxiv_finder/scoring.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder.scoring import (
    Thresholds, DEFAULT_THRESHOLDS, decide_match, match_rank,
    abstract_prefix_match, title_colon_match,
)


# ---------- date gate ----------

def test_date_implausible_always_rejects():
    # Even a perfect title + abstract is rejected if the date is implausible.
    d = decide_match(1.0, 1.0, authors_ok=True, date_ok=False)
    assert not d.accepted
    assert d.reason == "date_implausible"
    print("OK -- test_date_implausible_always_rejects")


# ---------- legacy title-only behavior (abstract_sim is None) ----------

def test_title_strong_accepts_without_abstract():
    d = decide_match(0.80, None, authors_ok=True, date_ok=True)
    assert d.accepted and d.reason == "title_strong"
    print("OK -- test_title_strong_accepts_without_abstract")


def test_weak_title_no_abstract_rejected():
    # No abstract embedding available → only the title path can fire.
    d = decide_match(0.60, None, authors_ok=True, date_ok=True)
    assert not d.accepted and d.reason == "below_thresholds"
    print("OK -- test_weak_title_no_abstract_rejected")


def test_title_only_still_needs_authors():
    d = decide_match(0.95, None, authors_ok=False, date_ok=True)
    assert not d.accepted and d.reason == "author_overlap_insufficient"
    print("OK -- test_title_only_still_needs_authors")


# ---------- abstract override (can bypass the author gate) ----------

def test_abstract_override_accepts_without_authors():
    # Near-identical abstract is conclusive even when authors don't overlap.
    d = decide_match(0.20, 0.985, authors_ok=False, date_ok=True)
    assert d.accepted and d.reason == "abstract_override"
    print("OK -- test_abstract_override_accepts_without_authors")


def test_abstract_override_respects_date_gate():
    d = decide_match(0.20, 0.99, authors_ok=False, date_ok=False)
    assert not d.accepted and d.reason == "date_implausible"
    print("OK -- test_abstract_override_respects_date_gate")


# ---------- compensatory paths (weak title rescued by abstract) ----------

def test_strong_abstract_accepts_weak_title():
    # title below 0.75 but abstract very strong, authors ok, and the title
    # still clears title_corrob (0.30) so the match is corroborated.
    d = decide_match(0.40, 0.96, authors_ok=True, date_ok=True)
    assert d.accepted and d.reason == "abstract_strong"
    print("OK -- test_strong_abstract_accepts_weak_title")


def test_abstract_strong_uncorroborated_rejected():
    # Strong abstract (>=0.95) but title near-zero AND author overlap weak
    # (< 4): same-subfield false-positive shape → rejected.
    d = decide_match(0.18, 0.96, authors_ok=True, date_ok=True,
                     author_overlap=2)
    assert not d.accepted and d.reason == "abstract_strong_uncorroborated"
    print("OK -- test_abstract_strong_uncorroborated_rejected")


def test_abstract_strong_corroborated_by_authors():
    # Same weak title, but a strong author overlap (>=4) corroborates it.
    d = decide_match(0.18, 0.96, authors_ok=True, date_ok=True,
                     author_overlap=5)
    assert d.accepted and d.reason == "abstract_strong"
    print("OK -- test_abstract_strong_corroborated_by_authors")


def test_abstract_092_no_longer_strong():
    # 0.92 used to accept; it now sits below abstract_strong (0.95) and,
    # with a weak title, falls through to below_thresholds.
    d = decide_match(0.40, 0.92, authors_ok=True, date_ok=True)
    assert not d.accepted and d.reason == "below_thresholds"
    print("OK -- test_abstract_092_no_longer_strong")


def test_title_abstract_pair_accepts():
    # Neither signal alone is conclusive, but together they pass.
    d = decide_match(0.60, 0.87, authors_ok=True, date_ok=True)
    assert d.accepted and d.reason == "title_abstract_pair"
    print("OK -- test_title_abstract_pair_accepts")


def test_pair_rejected_when_title_too_low():
    # abstract supports, but title below title_pair (0.55) → no pair path.
    d = decide_match(0.40, 0.87, authors_ok=True, date_ok=True)
    assert not d.accepted and d.reason == "below_thresholds"
    print("OK -- test_pair_rejected_when_title_too_low")


def test_mediocre_both_rejected():
    d = decide_match(0.60, 0.70, authors_ok=True, date_ok=True)
    assert not d.accepted and d.reason == "below_thresholds"
    print("OK -- test_mediocre_both_rejected")


# ---------- custom thresholds ----------

def test_custom_thresholds_change_outcome():
    lenient = Thresholds(abstract_strong=0.65)
    d = decide_match(0.40, 0.70, authors_ok=True, date_ok=True,
                     thresholds=lenient)
    assert d.accepted and d.reason == "abstract_strong"
    # Same inputs with default thresholds → rejected.
    d2 = decide_match(0.40, 0.70, authors_ok=True, date_ok=True)
    assert not d2.accepted
    print("OK -- test_custom_thresholds_change_outcome")


# ---------- hard rules H1 / H2 ----------

def test_abstract_prefix_match_identical_opening():
    a = ("We show that the small protein folds rapidly under fully native "
         "buffer conditions here.")
    b = ("We show that the small protein folds rapidly under fully native "
         "buffer, and then unfolds.")
    # First 12 words identical -> H1 fires.
    assert abstract_prefix_match(a, b)
    print("OK -- test_abstract_prefix_match_identical_opening")


def test_abstract_prefix_match_rejects_divergent_or_short():
    a = ("We show that the small protein folds rapidly under fully native "
         "buffer conditions here.")
    c = ("Here we instead report a completely different enzyme studied under "
         "other conditions entirely.")
    assert not abstract_prefix_match(a, c)
    # Too short to have a 12-word prefix.
    assert not abstract_prefix_match("short text here", "short text here")
    print("OK -- test_abstract_prefix_match_rejects_divergent_or_short")


def test_title_colon_match():
    assert title_colon_match("ProSPr: democratized AlphaFold",
                             "ProSPr: a totally reworded subtitle")
    # No colon anywhere -> rule does not apply.
    assert not title_colon_match("Protein folding study", "Protein folding study")
    # Different tool name before the colon.
    assert not title_colon_match("ProSPr: x", "DeepFold: x")
    print("OK -- test_title_colon_match")


def test_decide_match_hard_abstract_bypasses_authors():
    # H1: verbatim abstract opening -> accept even with no author overlap.
    d = decide_match(0.1, 0.5, authors_ok=False, date_ok=True,
                     hard_abstract=True)
    assert d.accepted and d.reason == "abstract_prefix"
    # Still gated by the date sanity check.
    d2 = decide_match(0.1, 0.5, authors_ok=False, date_ok=False,
                      hard_abstract=True)
    assert not d2.accepted and d2.reason == "date_implausible"
    print("OK -- test_decide_match_hard_abstract_bypasses_authors")


def test_decide_match_hard_title_needs_authors():
    # H2: exact pre-colon title -> accept, but only with author overlap.
    d = decide_match(0.2, None, authors_ok=True, date_ok=True, hard_title=True)
    assert d.accepted and d.reason == "title_colon"
    d2 = decide_match(0.2, None, authors_ok=False, date_ok=True, hard_title=True)
    assert not d2.accepted and d2.reason == "author_overlap_insufficient"
    print("OK -- test_decide_match_hard_title_needs_authors")


# ---------- match_rank ----------

def test_match_rank_falls_back_to_title_without_abstract():
    assert match_rank(0.8, None) == 0.8
    print("OK -- test_match_rank_falls_back_to_title_without_abstract")


def test_match_rank_blends_title_and_abstract():
    assert match_rank(0.6, 0.9) == 0.75
    # A higher blended score should rank above a lower one.
    assert match_rank(0.5, 0.95) > match_rank(0.7, 0.6)
    print("OK -- test_match_rank_blends_title_and_abstract")


if __name__ == "__main__":
    test_date_implausible_always_rejects()
    test_title_strong_accepts_without_abstract()
    test_weak_title_no_abstract_rejected()
    test_title_only_still_needs_authors()
    test_abstract_override_accepts_without_authors()
    test_abstract_override_respects_date_gate()
    test_strong_abstract_accepts_weak_title()
    test_abstract_strong_uncorroborated_rejected()
    test_abstract_strong_corroborated_by_authors()
    test_abstract_092_no_longer_strong()
    test_title_abstract_pair_accepts()
    test_pair_rejected_when_title_too_low()
    test_mediocre_both_rejected()
    test_custom_thresholds_change_outcome()
    test_abstract_prefix_match_identical_opening()
    test_abstract_prefix_match_rejects_divergent_or_short()
    test_title_colon_match()
    test_decide_match_hard_abstract_bypasses_authors()
    test_decide_match_hard_title_needs_authors()
    test_match_rank_falls_back_to_title_without_abstract()
    test_match_rank_blends_title_and_abstract()
    print("\nAll scoring tests passed.")
