"""Diagnose why Step 4 (title+author matching) is missing preprints.

Strategy:
  Step 5 (PMC full text scan) hits are essentially ground truth — the
  authors themselves declared the preprint DOI in the paper body, AND
  the DOI was reverse-validated against bioRxiv. So we KNOW the preprint
  exists in bioRxiv/medRxiv.

  For each Step 5 hit, Step 4 also ran (and missed) since pipeline order
  is 1→2→3→4→5. We look at Step 4's recorded data to understand why.

Failure modes we report:
  A. EuropePMC search returned 0 candidates  (the preprint isn't in EPMC's
     index, or our author query missed it).
  B. Candidates returned but all rejected — break down by reason:
       - title_similarity below threshold
       - author_overlap below threshold
       - date_ok = False
       - DOI not a bioRxiv/medRxiv DOI
  C. Best candidate scored OK but DOI didn't resolve on bioRxiv/medRxiv.

This tells us whether to:
  - Lower thresholds (most rejections are near-miss)
  - Change the query (no candidates returned at all)
  - Switch index source (EuropePMC missing recent preprints)

Usage:
    python tools/diagnose_step4.py results.jsonl
"""

from __future__ import annotations
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path):
    """Yield each non-empty JSON object from a JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", help="Path to results.jsonl")
    p.add_argument("--limit-examples", type=int, default=3,
                   help="How many examples to show per failure mode (default 3)")
    args = p.parse_args(argv)

    path = Path(args.results)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        return 2

    # Collect Step 5 hits (our ground truth set)
    step5_hits = []
    for o in load_jsonl(path):
        if o.get("matched_via") == "pmc_fulltext":
            step5_hits.append(o)

    if not step5_hits:
        print("No Step 5 hits found in this file. Step 4 cannot be "
              "diagnosed against ground truth — no comparison set.")
        return 0

    print(f"Found {len(step5_hits)} Step 5 hits to compare Step 4 against.")
    print()

    # ====================================================================
    # PART 1: Sanity check — did Step 4 actually run for all Step 5 hits?
    # ====================================================================
    step4_ran = 0
    step4_skipped = 0  # disabled or short-circuited (shouldn't happen here)
    step4_errored = 0

    # ====================================================================
    # PART 2: For each Step 5 hit where Step 4 ran, classify why Step 4 missed
    # ====================================================================
    failure_modes = Counter()
    examples_by_mode = defaultdict(list)

    # Reasons within "all_rejected" — extracted from per-candidate scores
    rejection_reasons = Counter()
    # Specific stats for near-misses
    title_sim_distribution = []
    author_overlap_distribution = []

    for hit in step5_hits:
        details = hit.get("details") or {}
        s4 = details.get("title_match") or {}

        if not s4 or not s4.get("tried"):
            step4_skipped += 1
            continue
        step4_ran += 1

        if s4.get("error"):
            step4_errored += 1
            failure_modes["E_error"] += 1
            examples_by_mode["E_error"].append({
                "pmid": hit.get("pmid"),
                "doi": hit.get("input_doi"),
                "true_preprint": hit.get("biorxiv_doi"),
                "error": s4.get("error"),
            })
            continue

        raw = s4.get("raw") or {}
        n_candidates = raw.get("n_candidates", 0)

        if n_candidates == 0:
            # No EuropePMC search hits at all
            failure_modes["A_no_candidates"] += 1
            if len(examples_by_mode["A_no_candidates"]) < args.limit_examples:
                examples_by_mode["A_no_candidates"].append({
                    "pmid": hit.get("pmid"),
                    "doi": hit.get("input_doi"),
                    "true_preprint": hit.get("biorxiv_doi"),
                    "true_server": hit.get("server"),
                    "title": (hit.get("input_title") or "")[:100],
                    "query": raw.get("query"),
                })
            continue

        if raw.get("all_rejected"):
            # Step 4 had candidates but rejected them all.
            # Look at the recorded per-candidate scores.
            all_scores = raw.get("all_scores") or []
            true_preprint_lower = (hit.get("biorxiv_doi") or "").lower().strip()

            # Did any of the candidates correspond to the TRUE preprint?
            found_true_in_candidates = False
            for s in all_scores:
                if (s.get("doi") or "").lower().strip() == true_preprint_lower:
                    found_true_in_candidates = True
                    sc = s.get("score") or {}
                    # Record why this exact match was rejected
                    title_sim = sc.get("title_similarity", 0.0)
                    aov = sc.get("author_overlap", 0)
                    ts_ok = title_sim >= 0.75
                    au_ok = sc.get("authors_ok", False)
                    dt_ok = sc.get("date_ok", True)
                    title_sim_distribution.append(title_sim)
                    author_overlap_distribution.append(aov)

                    if not ts_ok:
                        rejection_reasons["title_sim < 0.75"] += 1
                    if not au_ok:
                        rejection_reasons["author_overlap insufficient"] += 1
                    if not dt_ok:
                        rejection_reasons["date_ok = False"] += 1

                    failure_modes["B1_true_preprint_in_candidates_but_rejected"] += 1
                    if len(examples_by_mode["B1_true_preprint_in_candidates_but_rejected"]) < args.limit_examples:
                        examples_by_mode["B1_true_preprint_in_candidates_but_rejected"].append({
                            "pmid": hit.get("pmid"),
                            "doi": hit.get("input_doi"),
                            "true_preprint": hit.get("biorxiv_doi"),
                            "title": (hit.get("input_title") or "")[:100],
                            "title_similarity": title_sim,
                            "author_overlap": aov,
                            "authors_ok": au_ok,
                            "date_ok": dt_ok,
                            "n_candidates": n_candidates,
                            "query": raw.get("query"),
                        })
                    break

            if not found_true_in_candidates:
                # Step 4 got candidates but the RIGHT one wasn't among them
                failure_modes["B2_true_preprint_NOT_in_candidates"] += 1
                if len(examples_by_mode["B2_true_preprint_NOT_in_candidates"]) < args.limit_examples:
                    # Show what Step 4 DID see (best scoring candidate)
                    best_seen = max(
                        all_scores,
                        key=lambda s: (s.get("score") or {}).get("title_similarity", 0),
                        default=None,
                    )
                    examples_by_mode["B2_true_preprint_NOT_in_candidates"].append({
                        "pmid": hit.get("pmid"),
                        "doi": hit.get("input_doi"),
                        "true_preprint": hit.get("biorxiv_doi"),
                        "title": (hit.get("input_title") or "")[:100],
                        "n_candidates": n_candidates,
                        "best_seen_doi": (best_seen or {}).get("doi"),
                        "best_seen_title": (best_seen or {}).get("title", "")[:80] if best_seen else None,
                        "best_seen_score": (best_seen or {}).get("score"),
                        "query": raw.get("query"),
                    })
            continue

        # Could there be a case where Step 4 had best_but_unresolvable?
        if "best_but_unresolvable" in raw:
            failure_modes["C_doi_didnt_resolve"] += 1
            if len(examples_by_mode["C_doi_didnt_resolve"]) < args.limit_examples:
                examples_by_mode["C_doi_didnt_resolve"].append({
                    "pmid": hit.get("pmid"),
                    "doi": hit.get("input_doi"),
                    "true_preprint": hit.get("biorxiv_doi"),
                    "best_but_unresolvable": raw["best_but_unresolvable"],
                })
            continue

        # Shouldn't reach here for a Step-4 miss
        failure_modes["D_other"] += 1
        if len(examples_by_mode["D_other"]) < args.limit_examples:
            examples_by_mode["D_other"].append({
                "pmid": hit.get("pmid"),
                "raw_keys": sorted((raw or {}).keys()),
            })

    # ====================================================================
    # PART 3: Print summary
    # ====================================================================
    print("=" * 70)
    print("STEP 4 FAILURE BREAKDOWN")
    print(f"  (Using {step4_ran} Step-5 hits as ground truth)")
    print("=" * 70)
    print(f"  Step 4 ran for {step4_ran}/{len(step5_hits)} Step-5 hits")
    if step4_skipped:
        print(f"  Step 4 did NOT run for {step4_skipped} (disabled? bug?)")
    print()
    print("Failure mode breakdown:")
    total = sum(failure_modes.values()) or 1
    mode_labels = {
        "A_no_candidates": "A. EuropePMC search returned 0 candidates",
        "B1_true_preprint_in_candidates_but_rejected":
            "B1. True preprint WAS in candidates but rejected by scoring",
        "B2_true_preprint_NOT_in_candidates":
            "B2. EuropePMC returned candidates but TRUE preprint NOT among them",
        "C_doi_didnt_resolve":
            "C. Best candidate passed scoring but DOI didn't resolve",
        "E_error": "E. Step 4 threw an error",
        "D_other": "D. Other (unclassified)",
    }
    for mode, label in mode_labels.items():
        n = failure_modes.get(mode, 0)
        if n:
            print(f"  {label}")
            print(f"     {n:>4d}  ({100.0*n/total:.1f}%)")
    print()

    if failure_modes.get("B1_true_preprint_in_candidates_but_rejected"):
        print("WHY were true preprints rejected (B1):")
        for reason, n in rejection_reasons.most_common():
            print(f"  {reason:35s}: {n}")
        if title_sim_distribution:
            import statistics
            print(f"  title_similarity of true preprints: "
                  f"median={statistics.median(title_sim_distribution):.3f}, "
                  f"min={min(title_sim_distribution):.3f}, "
                  f"max={max(title_sim_distribution):.3f}")
            below_75 = sum(1 for x in title_sim_distribution if x < 0.75)
            print(f"  ({below_75}/{len(title_sim_distribution)} below "
                  f"current 0.75 threshold)")
        if author_overlap_distribution:
            print(f"  author_overlap of true preprints: "
                  f"median={statistics.median(author_overlap_distribution)}, "
                  f"min={min(author_overlap_distribution)}")
        print()

    # ====================================================================
    # PART 4: Print examples
    # ====================================================================
    print("=" * 70)
    print("EXAMPLES")
    print("=" * 70)
    for mode in mode_labels:
        if mode not in examples_by_mode:
            continue
        print(f"\n{mode_labels[mode]}:")
        print("-" * 70)
        for i, ex in enumerate(examples_by_mode[mode][:args.limit_examples], 1):
            print(f"  Example {i}:")
            for k, v in ex.items():
                v_str = str(v)
                if len(v_str) > 120:
                    v_str = v_str[:117] + "..."
                print(f"    {k}: {v_str}")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
