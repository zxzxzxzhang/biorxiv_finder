"""Step 1: fetch published-article abstracts for the A/B training set.

The PreprintToPaper dataset gives each bioRxiv PREPRINT's abstract but not the
PUBLISHED article's. To train the cross-encoder (A) and the fine-tuned
bi-encoder (B) we need true (published-text, preprint-text) pairs, so this
fetches the published abstract from EuropePMC for a sample of "Published"
pairs and writes one self-contained JSONL record per pair.

Output JSONL (one pair per line) — everything A/B training needs:
    published_doi, preprint_doi,
    pub_title, pub_abstract, pub_authors, pub_date,
    preprint_title, preprint_abstract, preprint_authors

Fetches run concurrently; each EuropePMC result is also cached in the shared
FileCache so re-runs and overlap with the eval harness are free. Re-runnable:
DOIs already in --out are skipped.

Usage:
    python tools/fetch_published_abstracts.py PreprintToPaper.csv \\
        --out ../p2p_train_abstracts.jsonl --limit 30000
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import sys
import time
import urllib.parse
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

from biorxiv_finder.http_utils import http_get_json, configure_rate  # noqa: E402
from biorxiv_finder.cache import FileCache                           # noqa: E402
from eval_with_preprinttopaper import _norm_doi                      # noqa: E402

_EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
# csv field-size limit — abstracts/JATS columns are large.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def _fetch_abstract(doi: str, cache: FileCache) -> str:
    """Fetch one published abstract from EuropePMC (cached). '' if none."""
    key = f"eval_pub_abstract:v1:{_norm_doi(doi)}"
    hit = cache.get(key)
    if hit is not None:
        return hit
    q = urllib.parse.quote(f'DOI:"{doi}"')
    url = f"{_EPMC}?query={q}&resultType=core&format=json&pageSize=1"
    abstract = ""
    try:
        data = http_get_json(url, timeout=15)
        results = (data.get("resultList") or {}).get("result") or []
        if results:
            abstract = (results[0].get("abstractText") or "").strip()
    except Exception:
        abstract = ""
    cache.set(key, abstract, ttl_seconds=60 * 60 * 24 * 60)
    return abstract


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="PreprintToPaper CSV")
    ap.add_argument("--out", default="../p2p_train_abstracts.jsonl",
                    help="Output JSONL (default: ../p2p_train_abstracts.jsonl "
                         "— i.e. under the glkb_match folder)")
    ap.add_argument("--cache-dir", default=".biorxiv_cache")
    ap.add_argument("--limit", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--rate", type=float, default=12.0,
                    help="Global EuropePMC request rate cap (req/s)")
    ap.add_argument("--budget-sec", type=int, default=10800,
                    help="Overall wall-clock budget; partial output is kept "
                         "if exceeded (default 3h)")
    args = ap.parse_args(argv)

    configure_rate(args.rate)
    cache = FileCache(args.cache_dir)

    # ---- Load "Published" rows --------------------------------------
    with open(args.dataset, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if "published" in (r.get("custom_status") or "").lower()]
    import random
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.limit]
    print(f"Published pairs selected: {len(rows)}", flush=True)

    # ---- Resume: skip pairs already written -------------------------
    done = set()
    outp = Path(args.out)
    if outp.exists():
        with outp.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["preprint_doi"])
                except Exception:
                    pass
        print(f"Resuming — {len(done)} pairs already in {args.out}", flush=True)

    todo = [r for r in rows
            if _norm_doi(r.get("biorxiv_doi", "")) not in done]
    print(f"To fetch: {len(todo)}", flush=True)

    # ---- Concurrent fetch -------------------------------------------
    t0 = time.time()
    n_written = n_with_abs = 0
    with outp.open("a", encoding="utf-8") as out, \
            cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for r in todo:
            pub_doi = (r.get("biorxiv_published_doi") or "").strip()
            if not pub_doi:
                continue
            futs[ex.submit(_fetch_abstract, pub_doi, cache)] = r
        try:
            for fut in cf.as_completed(futs, timeout=args.budget_sec):
                r = futs[fut]
                try:
                    pub_abstract = fut.result()
                except Exception:
                    pub_abstract = ""
                rec = {
                    "published_doi": (r.get("biorxiv_published_doi") or "").strip(),
                    "preprint_doi": _norm_doi(r.get("biorxiv_doi", "")),
                    "pub_title": r.get("crossref_title", "") or "",
                    "pub_abstract": pub_abstract,
                    "pub_authors": r.get("crossref_authors", "") or "",
                    "pub_date": r.get("crossref_publication_date", "") or "",
                    "preprint_title": r.get("biorxiv_title_last", "") or "",
                    "preprint_abstract": r.get("biorxiv_abstract_last", "") or "",
                    "preprint_authors": r.get("biorxiv_authors_last", "") or "",
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
                if pub_abstract:
                    n_with_abs += 1
                if n_written % 500 == 0:
                    out.flush()
                    rate = n_written / (time.time() - t0)
                    print(f"  {n_written}/{len(futs)}  with-abstract="
                          f"{n_with_abs}  ({rate:.1f}/s)", flush=True)
        except cf.TimeoutError:
            print(f"  budget {args.budget_sec}s exceeded — keeping partial "
                  f"output ({n_written} written).", flush=True)

    print(f"\nDone. Wrote {n_written} pairs ({n_with_abs} with a published "
          f"abstract) to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
