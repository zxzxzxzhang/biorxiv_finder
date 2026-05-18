"""Export pipeline matches to a CSV for manual ground-truth labeling.

Threshold tuning (scoring.Thresholds) and recall estimates are only as good
as the labels they are calibrated against. This tool turns a results.jsonl
into a review spreadsheet a human fills in.

What it exports:
  - Every medium-confidence match (Steps 4 & 6) — the precision-risk set.
    High-confidence matches (Steps 1-3) are structured links and trusted.
  - Optionally, a random sample of misses that DID surface candidates
    (--misses N) — the recall-risk set, where a real preprint may have
    been scored just below threshold.

Each row carries the article, the matched/candidate preprint, and the
scores, plus two blank columns:
  - verdict : fill with  correct | wrong | unsure
  - notes   : free text

Feed the labeled CSV back into tools/calibrate_thresholds.py.

Usage:
    python tools/export_for_labeling.py results.jsonl
    python tools/export_for_labeling.py results.jsonl --out labeling.csv --misses 100
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from typing import Any, Dict, List, Optional


def _score_of(detail: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the score dict out of a step's `raw`, whichever shape it is."""
    raw = detail.get("raw") or {}
    return raw.get("score") or {}


def _matched_preprint(detail: Dict[str, Any]) -> Dict[str, Any]:
    """Return {doi,title} of the matched preprint from a step detail."""
    raw = detail.get("raw") or {}
    rec = raw.get("matched_record") or raw.get("matched_candidate") or {}
    return {
        "doi": rec.get("doi") or detail.get("biorxiv_doi") or "",
        "title": rec.get("title") or "",
    }


def _winning_detail(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The step detail that produced the match."""
    via = record.get("matched_via")
    key = {"title_match": "title_match", "local_index": "local_index"}.get(via)
    if not key:
        return None
    return (record.get("details") or {}).get(key)


FIELDS = [
    "verdict", "notes",
    "pmid", "confidence", "matched_via", "decision_reason",
    "title_sim", "abstract_sim", "author_overlap",
    "article_surnames", "cand_surnames", "search_mode",
    "input_doi", "preprint_doi",
    "input_title", "preprint_title",
]


def _row_for_match(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    detail = _winning_detail(rec)
    if detail is None:
        return None
    score = _score_of(detail)
    pp = _matched_preprint(detail)
    raw = detail.get("raw") or {}
    return {
        "verdict": "",
        "notes": "",
        "pmid": rec.get("pmid", ""),
        "confidence": rec.get("confidence", ""),
        "matched_via": rec.get("matched_via", ""),
        "decision_reason": score.get("decision_reason", ""),
        "title_sim": score.get("title_similarity", ""),
        "abstract_sim": score.get("abstract_similarity", ""),
        "author_overlap": score.get("author_overlap", ""),
        "article_surnames": score.get("article_surnames", ""),
        "cand_surnames": score.get("cand_surnames", ""),
        "search_mode": raw.get("search_mode", ""),
        "input_doi": rec.get("input_doi", ""),
        "preprint_doi": pp["doi"],
        "input_title": rec.get("input_title", ""),
        "preprint_title": pp["title"],
    }


def _rows_for_miss(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One row per top rejected candidate of a miss (best-effort)."""
    out: List[Dict[str, Any]] = []
    details = rec.get("details") or {}
    for via, key in (("title_match", "title_match"), ("local_index", "local_index")):
        detail = details.get(key)
        if not detail:
            continue
        raw = detail.get("raw") or {}
        cands = raw.get("all_scores") or []
        if not cands:
            continue
        # take the single best-titled rejected candidate
        best = max(cands, key=lambda c: (c.get("score") or {}).get(
            "title_similarity", 0) or 0)
        score = best.get("score") or {}
        out.append({
            "verdict": "",
            "notes": "",
            "pmid": rec.get("pmid", ""),
            "confidence": "MISS",
            "matched_via": via,
            "decision_reason": score.get("decision_reason", ""),
            "title_sim": score.get("title_similarity", ""),
            "abstract_sim": score.get("abstract_similarity", ""),
            "author_overlap": score.get("author_overlap", ""),
            "article_surnames": score.get("article_surnames", ""),
            "cand_surnames": score.get("cand_surnames", ""),
            "search_mode": raw.get("search_mode", ""),
            "input_doi": rec.get("input_doi", ""),
            "preprint_doi": best.get("doi", ""),
            "input_title": rec.get("input_title", ""),
            "preprint_title": best.get("title", ""),
        })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="Path to results.jsonl")
    ap.add_argument("--out", default="labeling.csv", help="Output CSV (default: labeling.csv)")
    ap.add_argument("--misses", type=int, default=0,
                    help="Also sample N misses that had rejected candidates "
                         "(recall-risk set). Default 0.")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for the miss sample")
    args = ap.parse_args(argv)

    matches: List[Dict[str, Any]] = []
    misses_with_cands: List[Dict[str, Any]] = []
    with open(args.results, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("found") and rec.get("confidence") == "medium":
                matches.append(rec)
            elif not rec.get("found"):
                d = rec.get("details") or {}
                has_cand = any(
                    (d.get(k, {}).get("raw") or {}).get("all_scores")
                    for k in ("title_match", "local_index")
                )
                if has_cand:
                    misses_with_cands.append(rec)

    rows: List[Dict[str, Any]] = []
    for rec in matches:
        r = _row_for_match(rec)
        if r:
            rows.append(r)

    n_miss = 0
    if args.misses > 0 and misses_with_cands:
        random.seed(args.seed)
        sample = random.sample(misses_with_cands,
                               min(args.misses, len(misses_with_cands)))
        for rec in sample:
            mr = _rows_for_miss(rec)
            rows.extend(mr)
            n_miss += len(mr)

    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")
    print(f"  medium-confidence matches (precision set): {len(matches)}")
    print(f"  miss candidates sampled (recall set):      {n_miss}")
    print(f"  ({len(misses_with_cands)} misses had rejected candidates available)")
    print("\nFill the 'verdict' column with: correct | wrong | unsure")
    print("Then calibrate with: python tools/calibrate_thresholds.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
