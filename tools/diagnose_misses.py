"""Diagnose why articles miss.

Reads a results.jsonl and breaks down the misses by:
  - Whether the article had a DOI (no DOI → Steps 1+2 can't run)
  - Per-step error status
  - DOI prefix (publisher) of misses — to see if certain publishers
    systematically miss
  - Whether step3 found a candidate but rejected it (reverse-validation)
  - Publication year (preprint culture started ~2018)

Run:
    python tools/diagnose_misses.py results.jsonl
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def doi_prefix(doi):
    """Return the publisher prefix (everything before the first slash after 10.)."""
    if not doi:
        return None
    # "10.1016/j.cell.2024.01.001" → "10.1016"
    parts = doi.split("/", 1)
    if not parts:
        return None
    return parts[0]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", help="results.jsonl from a previous run")
    p.add_argument("--top", type=int, default=20,
                   help="Show top-N publishers among misses (default 20)")
    args = p.parse_args(argv)

    path = Path(args.jsonl)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        return 2

    total = 0
    found = 0
    miss = 0

    # Found breakdown
    found_by_step = Counter()
    found_by_server = Counter()

    # Miss breakdown
    miss_no_doi = 0
    miss_with_doi = 0
    miss_publisher = Counter()       # DOI prefix of misses
    miss_step_errors = Counter()     # which step had errors
    miss_step3_rejected_candidates = 0  # had candidate but reverse-validation rejected
    miss_step3_no_candidates = 0     # EuropePMC record had no preprint link

    # Step 4 sub-categories (among misses where step 4 was tried)
    miss_step4_no_candidates = 0       # EuropePMC author search returned 0
    miss_step4_all_rejected = 0        # had candidates but all rejected by scoring
    miss_step4_unresolvable = 0        # best passed scoring but DOI didn't resolve
    miss_step4_other = 0

    # Step 5 sub-categories (among misses where step 5 was tried)
    miss_step5_no_full_text = 0        # PMC didn't have full text (404 or empty)
    miss_step5_no_doi_in_text = 0      # full text fetched but no preprint DOI found
    miss_step5_all_rejected = 0        # found DOIs but all rejected (reverse fail)

    # Step-by-step "tried but no hit" counts
    step_tried_no_hit = {
        "biorxiv_pubs": 0,
        "crossref": 0,
        "europepmc": 0,
        "title_match": 0,
        "pmc_fulltext": 0,
        "local_index": 0,
    }

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1

            if o.get("found"):
                found += 1
                step = o.get("matched_via") or "?"
                server = o.get("server") or "?"
                found_by_step[step] += 1
                found_by_server[server] += 1
                continue

            miss += 1
            doi = o.get("input_doi")
            if not doi:
                miss_no_doi += 1
            else:
                miss_with_doi += 1
                pref = doi_prefix(doi)
                if pref:
                    miss_publisher[pref] += 1

            # Per-step diagnosis
            details = o.get("details") or {}
            for step_name in ("biorxiv_pubs", "crossref", "europepmc",
                              "title_match", "pmc_fulltext", "local_index"):
                sd = details.get(step_name)
                if not sd:
                    continue
                if sd.get("error"):
                    miss_step_errors[step_name] += 1
                if sd.get("tried") and not sd.get("found"):
                    step_tried_no_hit[step_name] += 1

            # Step 3-specific: did it have candidates that got rejected?
            ep = (details.get("europepmc") or {}).get("raw") or {}
            if ep.get("all_rejected"):
                miss_step3_rejected_candidates += 1
            elif ep.get("has_preprint_comment") is False:
                miss_step3_no_candidates += 1

            # Step 4-specific: WHY did it miss?
            s4d = details.get("title_match") or {}
            if s4d.get("tried") and not s4d.get("found") and not s4d.get("error"):
                s4_raw = s4d.get("raw") or {}
                if s4_raw.get("n_candidates", 0) == 0:
                    miss_step4_no_candidates += 1
                elif s4_raw.get("all_rejected"):
                    miss_step4_all_rejected += 1
                elif "best_but_unresolvable" in s4_raw:
                    miss_step4_unresolvable += 1
                else:
                    miss_step4_other += 1

            # Step 5-specific: WHY did it miss?
            s5d = details.get("pmc_fulltext") or {}
            if s5d.get("tried") and not s5d.get("found") and not s5d.get("error"):
                s5_raw = s5d.get("raw") or {}
                if s5_raw.get("full_text_available") is False:
                    miss_step5_no_full_text += 1
                elif s5_raw.get("n_candidates", 0) == 0:
                    miss_step5_no_doi_in_text += 1
                elif s5_raw.get("rejected"):
                    miss_step5_all_rejected += 1

    # ---- Output ----
    print(f"Total records:    {total}")
    print(f"  Found:          {found}  ({100*found/total:.1f}%)" if total else "")
    print(f"  Miss:           {miss}  ({100*miss/total:.1f}%)" if total else "")
    print()

    if found:
        print("Found breakdown (by step):")
        for step, n in found_by_step.most_common():
            print(f"  {step:20s} {n:>6d}  ({100*n/found:.1f}% of found)")
        print()
        print("Found breakdown (by server):")
        for srv, n in found_by_server.most_common():
            print(f"  {srv:20s} {n:>6d}  ({100*n/found:.1f}% of found)")
        print()

    if miss:
        print("Miss breakdown:")
        print(f"  no DOI:                          {miss_no_doi:>6d}  ({100*miss_no_doi/miss:.1f}% of miss)")
        print(f"  with DOI:                        {miss_with_doi:>6d}  ({100*miss_with_doi/miss:.1f}% of miss)")
        print()

        print("Step-by-step (out of misses):")
        print(f"  step 1 tried, no hit:  {step_tried_no_hit['biorxiv_pubs']:>6d}")
        print(f"  step 2 tried, no hit:  {step_tried_no_hit['crossref']:>6d}")
        print(f"  step 3 tried, no hit:  {step_tried_no_hit['europepmc']:>6d}")
        print(f"  step 4 tried, no hit:  {step_tried_no_hit['title_match']:>6d}")
        print(f"  step 5 tried, no hit:  {step_tried_no_hit['pmc_fulltext']:>6d}")
        print(f"  step 6 tried, no hit:  {step_tried_no_hit['local_index']:>6d}")
        if miss_step_errors:
            print()
            print("  step errors (HTTP failures, etc):")
            for step, n in miss_step_errors.most_common():
                print(f"    {step:20s} {n:>6d}")
        print()
        print("Step 3 diagnostic:")
        print(f"  had preprint candidate but reverse-rejected: {miss_step3_rejected_candidates:>6d}")
        print(f"  EuropePMC record had NO preprint link:       {miss_step3_no_candidates:>6d}")
        print()

        if (miss_step4_no_candidates or miss_step4_all_rejected
                or miss_step4_unresolvable or miss_step4_other):
            print("Step 4 diagnostic (why no hit):")
            print(f"  EuropePMC author search returned 0:           {miss_step4_no_candidates:>6d}")
            print(f"  got candidates, all rejected by scoring:      {miss_step4_all_rejected:>6d}")
            print(f"  best passed scoring but DOI didn't resolve:   {miss_step4_unresolvable:>6d}")
            if miss_step4_other:
                print(f"  other:                                        {miss_step4_other:>6d}")
            print()

        if (miss_step5_no_full_text or miss_step5_no_doi_in_text
                or miss_step5_all_rejected):
            print("Step 5 diagnostic (why no hit):")
            print(f"  PMC has no full text (paper not in OA):       {miss_step5_no_full_text:>6d}")
            print(f"  full text available, no preprint DOI inside:  {miss_step5_no_doi_in_text:>6d}")
            print(f"  found candidate DOIs, all rejected:           {miss_step5_all_rejected:>6d}")
            print()

        print(f"Top {args.top} publisher prefixes among misses (DOI prefix):")
        for pref, n in miss_publisher.most_common(args.top):
            print(f"  {pref:15s} {n:>6d}  ({100*n/miss_with_doi:.1f}% of with-DOI misses)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
