"""Layer 5 — unify the per-layer outputs into one fulltext index.

Merges:
  * fulltext_audit_cns.jsonl       (Layer 0: PMC OA membership)
  * manuscript_join_cns.jsonl      (Layer 1: PMC Author Manuscript fetch)
  * unpaywall_oa_cns.jsonl         (Layer 2: Unpaywall OA URL resolution)
  * fetch_oa_results.jsonl         (Layer 3: actually-downloaded OA text)
  * results_fulltext_cns_*.jsonl   (Layer 4: preprint matcher, latest)

Produces `fulltext_sources_cns.jsonl`, one row per article with a single
authoritative `fulltext_source` chosen by priority:

    pmc_oa            (user already has the OA Subset full text)
  > manuscript        (Layer 1, JATS XML on disk)
  > oa_local          (Layer 3 fetched + parsed text on disk)
  > preprint          (Layer 4 matched a preprint)
  > oa_url_only       (Layer 2 found a URL but Layer 3 couldn't fetch/parse)
  > none

Prints layered coverage stats.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import Counter


def _load(path: str) -> dict:
    out = {}
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            pmid = d.get("pmid")
            if pmid:
                out[pmid] = d
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", default="fulltext_audit_cns.jsonl")
    ap.add_argument("--manuscripts", default="manuscript_join_cns.jsonl")
    ap.add_argument("--unpaywall", default="unpaywall_oa_cns.jsonl")
    ap.add_argument("--oa-fetch", default="fetch_oa_results.jsonl")
    ap.add_argument("--tdm-fetch", default="crossref_tdm_results.jsonl",
                    help="results of tools/fetch_oa_via_crossref_tdm.py")
    ap.add_argument("--preprint",
                    default="results_fulltext_cns_s4v3.jsonl")
    ap.add_argument("--preprint-fetch",
                    default="preprint_fetch_results.jsonl",
                    help="output of tools/fetch_preprints.py (per-pmid local "
                         "preprint file paths)")
    ap.add_argument("--out", default="fulltext_sources_cns.jsonl")
    args = ap.parse_args(argv)

    audit = _load(args.audit)
    manu = _load(args.manuscripts)
    upw = _load(args.unpaywall)
    oa_fetch = _load(args.oa_fetch)
    tdm_fetch = _load(args.tdm_fetch)
    pre = _load(args.preprint)
    pre_fetch = _load(args.preprint_fetch)

    print(f"loaded: audit={len(audit):,} manuscripts={len(manu):,} "
          f"unpaywall={len(upw):,} oa_fetch={len(oa_fetch):,} "
          f"tdm_fetch={len(tdm_fetch):,} "
          f"preprint={len(pre):,} preprint_fetch={len(pre_fetch):,}")

    stats = Counter()
    sources = Counter()
    licenses = Counter()
    n = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for pmid, a in audit.items():
            n += 1
            row = {
                "pmid": pmid,
                "doi": a.get("doi", ""),
                "pmcid": a.get("pmcid", ""),
                "status": a.get("status"),         # pmc_oa / pmc_non_oa / no_pmc
                "year": a.get("year", ""),
                "journal": a.get("journal", ""),
            }

            # Layer 1 — manuscript
            m = manu.get(pmid) or {}
            if m.get("ok") and m.get("has_body"):
                row["manuscript_path"] = m.get("manuscript_path")
            elif m.get("ok"):
                row["manuscript_path_no_body"] = m.get("manuscript_path")

            # Layer 2 — Unpaywall (any record; even non-OA is useful to know)
            u = upw.get(pmid) or {}
            if u.get("ok"):
                row["unpaywall"] = {
                    "is_oa": u.get("is_oa"),
                    "url": u.get("oa_url"),
                    "url_for_pdf": u.get("url_for_pdf"),
                    "host_type": u.get("host_type"),
                    "version": u.get("version"),
                    "license": u.get("license"),
                }

            # Layer 3 — fetched text (Unpaywall URL → direct fetch)
            f3 = oa_fetch.get(pmid) or {}
            tdm = tdm_fetch.get(pmid) or {}
            chosen = f3 if f3.get("ok") else (tdm if tdm.get("ok") else {})
            if chosen.get("ok"):
                row["oa_local"] = {
                    "text_path": chosen.get("text_path"),
                    "raw_path": chosen.get("raw_path"),
                    "fmt": chosen.get("fmt"),
                    "n_chars": chosen.get("n_chars"),
                    "source_url": chosen.get("source_url"),
                    "channel": "unpaywall_direct" if f3.get("ok") else "crossref_tdm",
                }

            # Layer 4 — preprint match (DOI matched)
            p = pre.get(pmid) or {}
            if p.get("found"):
                row["preprint"] = {
                    "doi": p.get("biorxiv_doi"),
                    "server": p.get("server"),
                    "matched_via": p.get("matched_via"),
                    "confidence": p.get("confidence"),
                }
            # Layer 4-fetch — preprint actually downloaded to disk
            pf = pre_fetch.get(pmid) or {}
            if pf.get("ok"):
                row["preprint_local"] = {
                    "text_path": pf.get("text_path"),
                    "raw_path": pf.get("raw_path"),
                    "fmt": pf.get("fmt"),
                    "n_chars": pf.get("n_chars"),
                    "server": pf.get("server"),
                }

            # Pick the authoritative source (priority order).
            # On-disk full text beats DOI/URL-only references.
            if a.get("status") == "pmc_oa":
                src = "pmc_oa"
            elif "manuscript_path" in row:
                src = "manuscript"
            elif "oa_local" in row:
                src = "oa_local"
            elif "preprint_local" in row:
                src = "preprint_local"   # preprint matched AND file on disk
            elif "preprint" in row:
                src = "preprint_doi_only"
            elif row.get("unpaywall", {}).get("is_oa"):
                src = "oa_url_only"
            else:
                src = "none"
            row["fulltext_source"] = src
            stats[src] += 1
            sources[a.get("status")] += 1
            lic = (row.get("unpaywall") or {}).get("license") or ""
            if src in ("oa_local", "oa_url_only") and lic:
                licenses[lic] += 1

            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n{n:,} articles -> {args.out}")
    print(f"\nByStatus from audit:")
    for s in ("pmc_oa", "pmc_non_oa", "no_pmc"):
        print(f"  {s:11s}: {sources[s]:6,d}")

    print(f"\nFinal fulltext_source breakdown:")
    on_disk = ("pmc_oa", "manuscript", "oa_local", "preprint_local")
    ref_only = ("preprint_doi_only", "oa_url_only")
    order = on_disk + ref_only + ("none",)
    cum_disk = cum_any = 0
    for s in order:
        c = stats[s]
        if s in on_disk:
            cum_disk += c
        if s != "none":
            cum_any += c
        pct = 100 * c / n if n else 0
        cum_d_pct = 100 * cum_disk / n if n else 0
        cum_a_pct = 100 * cum_any / n if n else 0
        if s in on_disk:
            marker = f"  cum_on_disk={cum_disk:5,d} ({cum_d_pct:.1f}%)"
        elif s in ref_only:
            marker = f"  cum_with_ref={cum_any:5,d} ({cum_a_pct:.1f}%)"
        else:
            marker = ""
        print(f"  {s:18s}: {c:5,d} ({pct:.1f}%) {marker}")

    if licenses:
        print(f"\nLicenses observed for OA-URL/OA-Local layer:")
        for k, v in licenses.most_common(10):
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
