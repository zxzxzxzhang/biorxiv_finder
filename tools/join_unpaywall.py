"""Layer 2 — query Unpaywall per-DOI for OA URLs.

For the CNS articles NOT in PMC OA (pmc_non_oa + no_pmc), query Unpaywall
once per DOI to get `best_oa_location` (publisher OA, repository copy,
or preprint URL). Unpaywall is the canonical structured OA-resolution
service: free for research with an email, 100k req/day rate limit.

We use per-DOI (not the snapshot dump) because the CNS subset has only
~232 non-OA DOIs — 232 calls at 10/s finishes in <30 s, vs a ~100 GB
snapshot download. The pipeline's existing token-bucket throttle keeps us
polite.

Output: `unpaywall_oa_cns.jsonl`, one row per article with the URL +
host_type + version + license fields. No fetching is done here — Layer 3
(`tools/fetch_oa_fulltext.py`) does the actual downloads.

Usage:
    python tools/join_unpaywall.py \\
        --audit fulltext_audit_cns.jsonl \\
        --email zhangx2293@gmail.com \\
        --out unpaywall_oa_cns.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.http_utils import (        # noqa: E402
    http_get_json, configure_rate, HttpError,
)

_UP_BASE = "https://api.unpaywall.org/v2"


def _q_unpaywall(doi: str, email: str, timeout: int = 15):
    """Return the Unpaywall record for `doi` (or None on miss)."""
    url = f"{_UP_BASE}/{urllib.parse.quote(doi, safe='')}?email={email}"
    try:
        return http_get_json(url, timeout=timeout, max_retries=2)
    except HttpError as e:
        if e.status == 404:
            return None
        raise


def _best_loc_fields(d: dict) -> dict:
    """Pull the fields we care about from an Unpaywall record."""
    out = {"is_oa": bool(d.get("is_oa"))}
    loc = d.get("best_oa_location") or {}
    out["oa_url"] = (loc.get("url") or "").strip()
    out["url_for_pdf"] = (loc.get("url_for_pdf") or "").strip()
    out["url_for_landing"] = (loc.get("url_for_landing_page") or "").strip()
    out["host_type"] = loc.get("host_type") or ""
    out["version"] = loc.get("version") or ""
    out["license"] = loc.get("license") or ""
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", default="fulltext_audit_cns.jsonl")
    ap.add_argument("--email", default="zhangx2293@gmail.com",
                    help="contact email for Unpaywall API (required)")
    ap.add_argument("--out", default="unpaywall_oa_cns.jsonl")
    ap.add_argument("--rate", type=float, default=10.0,
                    help="requests/sec (Unpaywall allows 100k/day)")
    args = ap.parse_args(argv)

    configure_rate(args.rate)

    # Targets: NOT in PMC OA (both pmc_non_oa and no_pmc). pmc_oa articles
    # are out of scope — the user already has their full text.
    targets = []
    with open(args.audit, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("status") in ("pmc_non_oa", "no_pmc") and d.get("doi"):
                targets.append(d)
    print(f"target non-OA articles with a DOI: {len(targets):,}", flush=True)

    n_ok = n_oa = n_404 = n_err = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as out:
        for i, d in enumerate(targets, 1):
            try:
                rec = _q_unpaywall(d["doi"], args.email)
            except HttpError as e:
                n_err += 1
                out.write(json.dumps({
                    "pmid": d["pmid"], "doi": d["doi"], "status": d["status"],
                    "ok": False, "error": f"http: {e}",
                }) + "\n")
                continue
            if rec is None:
                n_404 += 1
                out.write(json.dumps({
                    "pmid": d["pmid"], "doi": d["doi"], "status": d["status"],
                    "ok": False, "error": "404 not in Unpaywall",
                }) + "\n")
                continue
            fields = _best_loc_fields(rec)
            n_ok += 1
            if fields["is_oa"]:
                n_oa += 1
            out.write(json.dumps({
                "pmid": d["pmid"], "doi": d["doi"], "status": d["status"],
                "ok": True, **fields,
            }, ensure_ascii=False) + "\n")

            if i % 50 == 0 or i == len(targets):
                rate = i / max(time.time() - t0, 0.001)
                print(f"  {i}/{len(targets)}  ok={n_ok} oa={n_oa} "
                      f"404={n_404} err={n_err}  ({rate:.1f}/s)", flush=True)

    print(f"\nDone. recorded={n_ok}  is_oa={n_oa}  404={n_404}  errors={n_err}")
    print(f"output -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
