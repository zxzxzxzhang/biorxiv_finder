"""Diff two results.jsonl runs — e.g. rule-based vs P4-classifier.

Real PubMed input has no ground truth, so we cannot score recall/precision
directly. Instead this compares two runs of the SAME articles and surfaces
exactly where they disagree, so the differences can be eyeballed:

  - P4-only matches : found by run B, missed by run A  (B's recall gain)
  - A-only matches  : found by run A, missed by run B  (B's regressions)
  - changed DOI     : both found, but a different preprint
  - same / both-miss: agreement

For each disagreement it prints the Step-6 score (title_sim, abstract_sim,
author_overlap, model_prob, decision_reason) so a human can judge whether the
extra matches are real.

Usage:
    python tools/compare_results.py results_rules.jsonl results_p4.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys


def _load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[d.get("pmid")] = d
    return out


def _doi(d):
    return (d.get("biorxiv_doi") or "").strip().lower()


def _step6_score(d):
    """Pull Step 6's winning-candidate score dict, if any."""
    s6 = (d.get("details") or {}).get("local_index") or {}
    return (s6.get("raw") or {}).get("score") or {}


def _fmt(d):
    sc = _step6_score(d)
    prob = sc.get("cross_prob", sc.get("model_prob"))
    return (f"via={d.get('matched_via')} conf={d.get('confidence')} "
            f"ts={sc.get('title_similarity')} as={sc.get('abstract_similarity')} "
            f"ao={sc.get('author_overlap')} "
            f"prob={prob} reason={sc.get('decision_reason')}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", help="baseline results.jsonl (e.g. rules)")
    ap.add_argument("run_b", help="comparison results.jsonl (e.g. P4)")
    ap.add_argument("--label-a", default="A/rules")
    ap.add_argument("--label-b", default="B/P4")
    ap.add_argument("--show", type=int, default=1000,
                    help="Max disagreements to print per category")
    args = ap.parse_args(argv)

    A = _load(args.run_a)
    B = _load(args.run_b)
    pmids = sorted(set(A) & set(B))
    only_a_keys = set(A) - set(B)
    only_b_keys = set(B) - set(A)
    if only_a_keys or only_b_keys:
        print(f"WARNING: {len(only_a_keys)} PMIDs only in {args.label_a}, "
              f"{len(only_b_keys)} only in {args.label_b} — comparing the "
              f"{len(pmids)} shared PMIDs.\n")

    found_a = sum(1 for p in pmids if A[p].get("found"))
    found_b = sum(1 for p in pmids if B[p].get("found"))

    both_same, changed, b_only, a_only, both_miss = [], [], [], [], []
    for p in pmids:
        fa, fb = A[p].get("found"), B[p].get("found")
        if fa and fb:
            (both_same if _doi(A[p]) == _doi(B[p]) else changed).append(p)
        elif fb and not fa:
            b_only.append(p)
        elif fa and not fb:
            a_only.append(p)
        else:
            both_miss.append(p)

    n = len(pmids)
    print("=" * 66)
    print(f"  {args.label_a}  vs  {args.label_b}   ({n} shared articles)")
    print("=" * 66)
    print(f"  {args.label_a:18s} found: {found_a}  ({100*found_a/n:.1f}%)")
    print(f"  {args.label_b:18s} found: {found_b}  ({100*found_b/n:.1f}%)")
    print(f"  net change: {found_b - found_a:+d}")
    print(f"\n  both found, same DOI : {len(both_same)}")
    print(f"  both found, diff DOI : {len(changed)}")
    print(f"  {args.label_b}-only (gain)   : {len(b_only)}")
    print(f"  {args.label_a}-only (loss)   : {len(a_only)}")
    print(f"  both miss            : {len(both_miss)}")

    def _dump(title, keys, src):
        if not keys:
            return
        print(f"\n--- {title} ({len(keys)}) ---")
        for p in keys[:args.show]:
            d = src[p]
            t = (d.get("input_title") or "")[:62]
            print(f"  pmid={p}  {_doi(d)}")
            print(f"    {t}")
            print(f"    {_fmt(d)}")

    _dump(f"{args.label_b}-ONLY matches — P4's recall gain, inspect for FPs",
          b_only, B)
    _dump(f"{args.label_a}-ONLY matches — P4 regressions, inspect",
          a_only, A)
    _dump("CHANGED DOI — B picked a different preprint", changed, B)
    return 0


if __name__ == "__main__":
    sys.exit(main())
