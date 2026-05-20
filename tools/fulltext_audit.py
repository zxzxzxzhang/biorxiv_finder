"""Audit full-text availability for a PubMed XML file.

Scoped slice of the full-text-finder plan (Phase 0 + the Phase-4 measurement),
run against a single PubMed update file:

  tag  — label every article by where its full text already is:
           pmc_oa      : in the PMC Open Access Subset (the user already has
                         this full text in bulk)
           pmc_non_oa  : has a PMCID, in PMC, but NOT in the OA Subset
           no_pmc      : not in PMC at all
  join — given a biorxiv_finder results.jsonl, measure, for the articles NOT
         in PMC OA, how many a preprint match recovers.

PMC OA membership comes from PMC's oa_file_list.csv (columns:
File, Article Citation, Accession ID [PMCID], Last Updated, PMID, License).

Usage:
    python tools/fulltext_audit.py tag <pubmed.xml.gz> \\
        --oa-list ../data/oa_file_list.csv --out fulltext_audit.jsonl
    python tools/fulltext_audit.py join --audit fulltext_audit.jsonl \\
        --results results_fulltext.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.parse_pubmed_xml import iter_articles          # noqa: E402
from biorxiv_finder.article_filter import filter_from_args         # noqa: E402


def _norm_pmcid(x: str) -> str:
    x = (x or "").strip().upper()
    if x and not x.startswith("PMC"):
        x = "PMC" + x
    return x


def load_oa_index(path: str):
    """Read oa_file_list.csv -> (set of OA PMIDs, set of OA PMCIDs)."""
    oa_pmids, oa_pmcids = set(), set()
    csv.field_size_limit(10 ** 7)
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        next(r, None)                                   # header
        for row in r:
            if len(row) < 5:
                continue
            pmcid = _norm_pmcid(row[2])
            pmid = (row[4] or "").strip()
            if pmcid:
                oa_pmcids.add(pmcid)
            if pmid:
                oa_pmids.add(pmid)
    return oa_pmids, oa_pmcids


def cmd_tag(args) -> int:
    oa_pmids, oa_pmcids = load_oa_index(args.oa_list)
    print(f"PMC OA index: {len(oa_pmids):,} PMIDs / {len(oa_pmcids):,} PMCIDs",
          flush=True)

    filt = filter_from_args(preset=args.journal_preset) \
        if args.journal_preset else None

    stat = Counter()
    n = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for art in iter_articles(args.input):
            if filt is not None and not filt.matches(art):
                continue
            n += 1
            pmcid = _norm_pmcid(art.pmcid or "")
            in_oa = art.pmid in oa_pmids or (pmcid and pmcid in oa_pmcids)
            if in_oa:
                status = "pmc_oa"
            elif pmcid:
                status = "pmc_non_oa"
            else:
                status = "no_pmc"
            stat[status] += 1
            out.write(json.dumps({
                "pmid": art.pmid, "doi": art.doi or "", "pmcid": pmcid,
                "year": art.year or "", "journal": art.journal or "",
                "status": status,
            }, ensure_ascii=False) + "\n")

    print(f"\n{n:,} articles -> {args.out}")
    for s in ("pmc_oa", "pmc_non_oa", "no_pmc"):
        print(f"  {s:11s}: {stat[s]:6,d}  ({100*stat[s]/n:.1f}%)")
    non_oa = stat["pmc_non_oa"] + stat["no_pmc"]
    print(f"  --> NOT in PMC OA (preprint-recall target): "
          f"{non_oa:,} ({100*non_oa/n:.1f}%)")
    return 0


def cmd_join(args) -> int:
    status = {}
    with open(args.audit, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                status[d["pmid"]] = d["status"]
    found = {}
    with open(args.results, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                found[d["pmid"]] = bool(d.get("found"))

    tot, hit = Counter(), Counter()
    for pmid, st in status.items():
        if st == "pmc_oa":
            continue
        tot[st] += 1
        if found.get(pmid):
            hit[st] += 1

    print("preprint recall on articles NOT in PMC OA:")
    g_t = g_h = 0
    for st in ("pmc_non_oa", "no_pmc"):
        t, h = tot[st], hit[st]
        g_t += t
        g_h += h
        if t:
            print(f"  {st:11s}: {h:,}/{t:,} recovered by preprint "
                  f"({100*h/t:.1f}%)")
    if g_t:
        print(f"  TOTAL non-OA : {g_h:,}/{g_t:,} ({100*g_h/g_t:.1f}%)")

    n = len(status)
    oa = sum(1 for s in status.values() if s == "pmc_oa")
    cov = oa + g_h
    print(f"\nfull-text coverage of the file:")
    print(f"  already have (PMC OA)     : {oa:,}")
    print(f"  + recovered via preprint  : {g_h:,}")
    print(f"  = {cov:,}/{n:,} ({100*cov/n:.1f}%)   "
          f"still missing: {n-cov:,}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tag", help="tag a PubMed XML file by PMC OA membership")
    t.add_argument("input", help="PubMed .xml / .xml.gz / directory")
    t.add_argument("--oa-list", default="../data/oa_file_list.csv")
    t.add_argument("--out", default="fulltext_audit.jsonl")
    t.add_argument("--journal-preset", default=None,
                   help="apply biorxiv_finder's journal filter (e.g. 'cns')")
    t.set_defaults(func=cmd_tag)

    j = sub.add_parser("join", help="measure preprint recall on non-OA articles")
    j.add_argument("--audit", default="fulltext_audit.jsonl")
    j.add_argument("--results", default="results_fulltext.jsonl")
    j.set_defaults(func=cmd_join)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
