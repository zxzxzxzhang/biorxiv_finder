"""Layer 1 — fetch JATS XML for PMC Author-Manuscript articles via efetch.

For the CNS articles tagged `pmc_non_oa` (in PMC but not in the OA Subset),
most are NIH-funded papers deposited under the Public Access Policy and live
in the NIHPA Author Manuscripts collection. NCBI E-utilities `efetch` with
`db=pmc` returns their full JATS XML (carries the
`<custom-meta><meta-name>pmc-collection-title</meta-name>
<meta-value>NIHPA Author Manuscripts</meta-value>` marker; text-mining is
restricted-by-pmc but internal use is fine for the KG pipeline).

This is per-PMCID rather than parsing the ~18 GB of baseline tar.gz bulk
packages — for ~92 articles it's far simpler, and idempotent (skips any
PMCID whose XML is already on disk).

Usage:
    python tools/fetch_author_manuscripts.py \\
        --audit fulltext_audit_cns.jsonl \\
        --out manuscript_join_cns.jsonl \\
        --dir ../data/pmc_manuscripts
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.http_utils import (        # noqa: E402
    http_get_text, configure_rate, HttpError,
)

_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _fetch_pmc_xml(pmcid_num: str, timeout: int = 30) -> str:
    """Return the JATS XML for a PMC article id (numeric, no 'PMC' prefix).

    Raises HttpError on permanent failure.
    """
    url = f"{_EFETCH}?db=pmc&id={pmcid_num}&format=xml"
    text = http_get_text(url, timeout=timeout, max_retries=2)
    return text or ""


def _xml_looks_substantial(xml: str) -> bool:
    """Heuristic: a "real" full-text JATS XML has a <body> with at least
    one <p>. Restricted/withdrawn articles return only metadata."""
    if not xml or "<body" not in xml:
        return False
    # Cheapest possible substance check
    body_idx = xml.find("<body")
    return ("<p>" in xml[body_idx:body_idx + 100_000]
            or "<p " in xml[body_idx:body_idx + 100_000])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", default="fulltext_audit_cns.jsonl",
                    help="audit jsonl from tools/fulltext_audit.py tag")
    ap.add_argument("--out", default="manuscript_join_cns.jsonl")
    ap.add_argument("--dir", default="../data/pmc_manuscripts",
                    help="output directory for per-PMCID XML files")
    ap.add_argument("--rate", type=float, default=3.0,
                    help="requests/sec (NCBI allows 3 without API key)")
    args = ap.parse_args(argv)

    configure_rate(args.rate)
    outdir = Path(args.dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    # Targets: pmc_non_oa articles. (pmc_oa articles already have full text;
    # no_pmc articles are not in PMC and won't be in author manuscripts.)
    targets = []
    with open(args.audit, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("status") == "pmc_non_oa" and d.get("pmcid"):
                targets.append(d)
    print(f"target pmc_non_oa articles: {len(targets):,}", flush=True)

    n_fetched = n_substantial = n_skipped = n_failed = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as out:
        for i, d in enumerate(targets, 1):
            pmcid = d["pmcid"]
            pmcid_num = pmcid.replace("PMC", "")
            outpath = outdir / f"{pmcid}.xml"

            if outpath.exists() and outpath.stat().st_size > 0:
                n_skipped += 1
                xml = outpath.read_text(encoding="utf-8", errors="replace")
            else:
                try:
                    xml = _fetch_pmc_xml(pmcid_num)
                except HttpError as e:
                    n_failed += 1
                    out.write(json.dumps({
                        "pmid": d["pmid"], "pmcid": pmcid, "ok": False,
                        "error": f"http: {e}",
                    }) + "\n")
                    continue
                if not xml or "<article" not in xml:
                    n_failed += 1
                    out.write(json.dumps({
                        "pmid": d["pmid"], "pmcid": pmcid, "ok": False,
                        "error": "empty or non-article response",
                    }) + "\n")
                    continue
                outpath.write_text(xml, encoding="utf-8")
                n_fetched += 1

            has_body = _xml_looks_substantial(xml)
            if has_body:
                n_substantial += 1
            out.write(json.dumps({
                "pmid": d["pmid"], "pmcid": pmcid, "ok": True,
                "manuscript_path": str(outpath),
                "has_body": has_body,
                "from_cache": outpath.exists() and not has_body and False,
            }, ensure_ascii=False) + "\n")

            if i % 20 == 0 or i == len(targets):
                rate = i / max(time.time() - t0, 0.001)
                print(f"  {i}/{len(targets)}  fetched={n_fetched} "
                      f"skip-existing={n_skipped} fail={n_failed} "
                      f"substantial={n_substantial}  ({rate:.1f}/s)",
                      flush=True)

    print(f"\nDone. fetched={n_fetched}  skipped(cached)={n_skipped}  "
          f"failed={n_failed}  with-full-body={n_substantial}")
    print(f"manuscripts -> {outdir}")
    print(f"join         -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
