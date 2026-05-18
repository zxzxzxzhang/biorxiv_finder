"""Calibrate the Step 4 / Step 6 match thresholds against ground truth.

Ground truth comes for free from Step 5: a `pmc_fulltext` hit validated by
`reverse_published_field` means the authors declared the preprint DOI in their
own paper body AND bioRxiv's `published` field points back to this article —
so we KNOW the correct preprint DOI for that PMID.

Crucially, the pipeline runs 1→2→3→4→5→6 and short-circuits, so a Step 5
reverse-validated hit means Step 4 already ran and *missed*. Step 4 records
every candidate it scored in `details.title_match.raw.all_scores`. That gives
us, per ground-truth PMID:
  - the TRUE preprint DOI (from Step 5)
  - a set of scored candidates, each labelled correct / distractor by DOI

This script sweeps `scoring.Thresholds` over those labelled candidates and
reports, for each threshold combination:
  - recall    — fraction of ground-truth PMIDs whose true preprint would now
                be accepted
  - precision — fraction of accepted candidates that are the true preprint

Use it to pick thresholds that maximise recall without tanking precision.

Caveats:
  - `all_scores` is capped at 10 candidates per PMID, so a true preprint
    ranked >10 is invisible here (recall is a slight under-estimate).
  - Only meaningful on a results.jsonl produced by a run WITH embeddings
    (older rows have no `abstract_similarity`).

Usage:
    python tools/calibrate_thresholds.py results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.scoring import Thresholds, decide_match, DEFAULT_THRESHOLDS


# One labelled candidate: the four scoring signals + whether it is the
# correct preprint for its PMID.
Candidate = Dict[str, Any]
# Per-PMID eval row: (true_doi, [candidates]).
EvalRow = Tuple[str, List[Candidate]]


def _norm_doi(d: Optional[str]) -> str:
    return (d or "").strip().lower()


def load_eval_rows(results_path: Path) -> List[EvalRow]:
    """Extract labelled (true_doi, candidates) rows from a results.jsonl."""
    rows: List[EvalRow] = []
    n_lines = 0
    n_ground_truth = 0
    n_with_step4 = 0

    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Ground truth: Step 5 reverse-validated hit.
            if obj.get("matched_via") != "pmc_fulltext":
                continue
            details = obj.get("details") or {}
            s5 = (details.get("pmc_fulltext") or {}).get("raw") or {}
            if s5.get("validation") != "reverse_published_field":
                continue
            true_doi = _norm_doi(obj.get("biorxiv_doi") or s5.get("matched_doi"))
            if not true_doi:
                continue
            n_ground_truth += 1

            # Step 4's recorded candidate scores for this same PMID.
            s4 = (details.get("title_match") or {}).get("raw") or {}
            all_scores = s4.get("all_scores") or []
            if not all_scores:
                continue
            n_with_step4 += 1

            cands: List[Candidate] = []
            for entry in all_scores:
                score = entry.get("score") or {}
                cands.append({
                    "doi": _norm_doi(entry.get("doi")),
                    "title_similarity": score.get("title_similarity", 0.0),
                    "abstract_similarity": score.get("abstract_similarity"),
                    "authors_ok": bool(score.get("authors_ok")),
                    "date_ok": bool(score.get("date_ok", True)),
                })
            rows.append((true_doi, cands))

    print(f"Scanned {n_lines} result rows: "
          f"{n_ground_truth} Step 5 reverse-validated ground-truth PMIDs, "
          f"{n_with_step4} with usable Step 4 candidate scores.")
    n_abs = sum(
        1 for _td, cs in rows for c in cs
        if c["abstract_similarity"] is not None
    )
    n_total = sum(len(cs) for _td, cs in rows)
    print(f"Candidate rows: {n_total} total, {n_abs} carry abstract_similarity "
          f"({100.0 * n_abs / n_total:.0f}%).")
    if n_abs == 0:
        print("WARNING: no abstract similarity data — re-run the pipeline with "
              "embeddings enabled before calibrating.")
    return rows


def evaluate(rows: List[EvalRow], th: Thresholds) -> Dict[str, float]:
    """Run decide_match over every candidate; return recall / precision."""
    recovered = 0
    accepts_total = 0
    accepts_correct = 0

    for true_doi, cands in rows:
        pmid_recovered = False
        for c in cands:
            d = decide_match(
                c["title_similarity"], c["abstract_similarity"],
                c["authors_ok"], c["date_ok"], thresholds=th,
            )
            if not d.accepted:
                continue
            accepts_total += 1
            if c["doi"] == true_doi:
                accepts_correct += 1
                pmid_recovered = True
        if pmid_recovered:
            recovered += 1

    n = len(rows) or 1
    return {
        "recall": recovered / n,
        "precision": accepts_correct / accepts_total if accepts_total else 1.0,
        "recovered": recovered,
        "accepts_total": accepts_total,
        "false_accepts": accepts_total - accepts_correct,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results", help="Path to results.jsonl (run with embeddings)")
    p.add_argument("--top", type=int, default=15,
                   help="Show the top N threshold combinations (default: 15)")
    args = p.parse_args(argv)

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Not found: {results_path}", file=sys.stderr)
        return 1

    rows = load_eval_rows(results_path)
    if not rows:
        print("No usable ground-truth rows; cannot calibrate.", file=sys.stderr)
        return 1

    # Baseline: current shipped defaults.
    base = evaluate(rows, DEFAULT_THRESHOLDS)
    print(
        f"\nBaseline (current defaults): recall={base['recall']:.3f} "
        f"precision={base['precision']:.3f} "
        f"recovered={base['recovered']}/{len(rows)} "
        f"false_accepts={base['false_accepts']}"
    )

    # Sweep grid. title_strong stays at 0.75 (matches the literature default).
    grid_abstract_strong = [0.88, 0.90, 0.92, 0.94]
    grid_abstract_pair = [0.80, 0.83, 0.85, 0.88]
    grid_title_pair = [0.45, 0.55, 0.65]
    grid_abstract_override = [0.96, 0.97, 0.98]

    results: List[Tuple[Dict[str, float], Thresholds]] = []
    for a_s, a_p, t_p, a_o in product(
        grid_abstract_strong, grid_abstract_pair,
        grid_title_pair, grid_abstract_override,
    ):
        if a_p > a_s:  # "pair" abstract level shouldn't exceed the "strong" one
            continue
        th = Thresholds(
            title_strong=0.75, title_pair=t_p,
            abstract_strong=a_s, abstract_pair=a_p, abstract_override=a_o,
        )
        results.append((evaluate(rows, th), th))

    # Rank: recall first, precision as tie-breaker.
    results.sort(key=lambda r: (r[0]["recall"], r[0]["precision"]), reverse=True)

    print(f"\nTop {args.top} threshold combinations (by recall, then precision):")
    print(f"{'recall':>7} {'prec':>6} {'recov':>7} {'falseacc':>9}  "
          f"{'abs_strong':>10} {'abs_pair':>9} {'title_pair':>10} "
          f"{'abs_override':>12}")
    for metrics, th in results[:args.top]:
        print(
            f"{metrics['recall']:7.3f} {metrics['precision']:6.3f} "
            f"{metrics['recovered']:7d} {metrics['false_accepts']:9d}  "
            f"{th.abstract_strong:10.2f} {th.abstract_pair:9.2f} "
            f"{th.title_pair:10.2f} {th.abstract_override:12.2f}"
        )

    print("\nApply a chosen combination by editing the defaults in "
          "biorxiv_finder/scoring.py (class Thresholds).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
