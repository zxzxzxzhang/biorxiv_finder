"""Layer 4-fetch — pull the actual preprint files for the L4 DOI matches.

For each (PMID, preprint_doi, server) in `results_fulltext_cns_s4v3.jsonl`
that is on a non-OA article and has NO manuscript / oa_local file yet,
download the preprint full text from its server.

Strategy per server:
  research_square — direct PDF via /article/{rs-id}/v{N}.pdf (302 → S3 CDN)
  authorea        — direct PDF download
  psyarxiv (osf)  — OSF download endpoint
  biorxiv/medrxiv — Cloudflare-protected; left to a dedicated tool
                    (`tools/fetch_biorxiv_fulltext.py`) that uses the
                    official S3 TDM channel rather than scraping.

Output:
  raw  -> ../data/preprints_raw/{pmid}/{filename}
  text -> ../data/preprints_text/{pmid}.json
  log  -> preprint_fetch_results.jsonl  /  preprint_fetch_failures.jsonl

Usage:
  python tools/fetch_preprints.py \\
      --audit fulltext_audit_cns.jsonl \\
      --manuscripts manuscript_join_cns.jsonl \\
      --oa-fetch fetch_oa_results.jsonl \\
      --preprint results_fulltext_cns_s4v3.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Optional, Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.http_utils import configure_rate, _THROTTLE   # noqa: E402

_UA = ("biorxiv_finder/fulltext (research; "
       "mailto:zhangx2293@gmail.com)")


def _get_bytes(url: str, timeout: int = 60) -> Optional[tuple[bytes, str, str]]:
    _THROTTLE.wait()
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read(80 * 1024 * 1024 + 1)
            if len(data) > 80 * 1024 * 1024:
                return None
            return data, (r.headers.get("Content-Type") or "").split(";")[0].strip(), r.geturl()
    except Exception:
        return None


def _rs_pdf_url(doi: str) -> Optional[str]:
    """Research Square: 10.21203/rs.3.rs-XXXXX/vN -> /article/rs-XXXXX/vN.pdf"""
    m = re.match(r"10\.21203/(?:rs\.3\.)?(rs-\d+)(?:/v(\d+))?", doi.strip(), re.I)
    if not m:
        return None
    rsid, ver = m.group(1), (m.group(2) or "1")
    return f"https://www.researchsquare.com/article/{rsid}/v{ver}.pdf"


def _authorea_pdf_url(doi: str) -> Optional[str]:
    """Authorea preprint DOIs map predictably to download URLs."""
    m = re.match(r"10\.22541/(?:au|preprints)\.(\d+\.\d+)(?:/v(\d+))?",
                 doi.strip(), re.I)
    if not m:
        return None
    aid, ver = m.group(1), (m.group(2) or "1")
    # Authorea's download path varies; try the canonical
    return f"https://authorea.com/api/users/file?doi=10.22541/au.{aid}/v{ver}"


def _osf_pdf_url(doi: str) -> Optional[str]:
    """PsyArXiv / OSF preprints. DOI like 10.31234/osf.io/{guid}_v{N}."""
    m = re.match(r"10\.31234/osf\.io/([a-z0-9]+)(?:_v(\d+))?", doi.strip(), re.I)
    if not m:
        return None
    guid = m.group(1)
    return f"https://osf.io/download/{guid}/"


def _parse_pdf(body: bytes) -> Dict[str, Any]:
    import pdfplumber
    parts, secs = [], []
    with pdfplumber.open(io.BytesIO(body)) as pdf:
        for i, page in enumerate(pdf.pages):
            t = page.extract_text() or ""
            if t.strip():
                parts.append(t)
                secs.append({"name": f"page_{i+1}", "text": t})
    full = "\n\n".join(parts)
    return {"fmt": "pdf", "full_text": full, "sections": secs, "n_chars": len(full)}


def _fetch_one(pmid: str, doi: str, server: str, raw_dir: Path, text_dir: Path
               ) -> Dict[str, Any]:
    if server == "research_square":
        url = _rs_pdf_url(doi)
    elif server == "authorea":
        url = _authorea_pdf_url(doi)
    elif server in ("osf", "psyarxiv"):
        url = _osf_pdf_url(doi)
    elif server in ("biorxiv", "medrxiv"):
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": "cloudflare_use_s3_tool",
                "note": "use tools/fetch_biorxiv_fulltext.py via S3"}
    else:
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": f"unsupported_server:{server}"}
    if not url:
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": f"no_url_pattern_for:{server}:{doi}"}

    got = _get_bytes(url)
    if got is None:
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": f"fetch_failed_{server}",
                "tried_url": url}
    body, ct, final_url = got
    if body[:4] != b"%PDF":
        # Some servers serve HTML if the article is moved / cookie required
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": f"not_a_pdf ct={ct}",
                "tried_url": final_url}

    raw_subdir = raw_dir / pmid
    raw_subdir.mkdir(parents=True, exist_ok=True)
    fname = re.sub(r"[^A-Za-z0-9._-]+", "_", urllib.parse.urlparse(final_url).path)
    raw_path = raw_subdir / (fname.strip("_")[:120] + ".pdf")
    raw_path.write_bytes(body)

    try:
        parsed = _parse_pdf(body)
    except Exception as e:
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": f"parse_failed:{type(e).__name__}:{e}",
                "raw_path": str(raw_path)}

    text_dir.mkdir(parents=True, exist_ok=True)
    out = {"pmid": pmid, "doi": doi, "server": server,
           "source_url": final_url, **parsed,
           "raw_path": str(raw_path)}
    text_path = text_dir / f"{pmid}.json"
    text_path.write_text(json.dumps(out, ensure_ascii=False))
    out["ok"] = True
    out["text_path"] = str(text_path)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", default="fulltext_audit_cns.jsonl")
    ap.add_argument("--manuscripts", default="manuscript_join_cns.jsonl")
    ap.add_argument("--oa-fetch", default="fetch_oa_results.jsonl")
    ap.add_argument("--preprint", default="results_fulltext_cns_s4v3.jsonl")
    ap.add_argument("--raw-dir",
                    default="/nfs/turbo/umms-drjieliu/proj/glkb_match/"
                            "data/preprints_raw")
    ap.add_argument("--text-dir",
                    default="/nfs/turbo/umms-drjieliu/proj/glkb_match/"
                            "data/preprints_text")
    ap.add_argument("--results", default="preprint_fetch_results.jsonl")
    ap.add_argument("--failures", default="preprint_fetch_failures.jsonl")
    ap.add_argument("--rate", type=float, default=2.0,
                    help="requests/sec (polite to small preprint servers)")
    args = ap.parse_args(argv)

    configure_rate(args.rate)
    raw_dir = Path(args.raw_dir).resolve()
    text_dir = Path(args.text_dir).resolve()

    audit = {json.loads(l)["pmid"]: json.loads(l)
             for l in open(args.audit) if l.strip()}
    manu = {json.loads(l)["pmid"]: json.loads(l)
            for l in open(args.manuscripts) if l.strip()}
    oa3 = {json.loads(l)["pmid"]: json.loads(l)
           for l in open(args.oa_fetch) if l.strip()}
    pre = {json.loads(l)["pmid"]: json.loads(l)
           for l in open(args.preprint) if l.strip()}

    targets = []
    for pmid, a in audit.items():
        if a["status"] == "pmc_oa":
            continue
        if (manu.get(pmid) or {}).get("has_body"):
            continue
        if (oa3.get(pmid) or {}).get("ok"):
            continue
        p = pre.get(pmid) or {}
        if not p.get("found"):
            continue
        targets.append({
            "pmid": pmid,
            "doi": p.get("biorxiv_doi"),
            "server": p.get("server"),
        })
    print(f"target preprints (L4 unique on non-OA, no L1/L3 file yet): "
          f"{len(targets)}", flush=True)
    from collections import Counter
    by_srv = Counter(t["server"] for t in targets)
    print(f"  by server: {dict(by_srv)}")

    n_ok = n_skip_cf = n_fail = 0
    with open(args.results, "w", encoding="utf-8") as fok, \
            open(args.failures, "w", encoding="utf-8") as fbad:
        for i, t in enumerate(targets, 1):
            r = _fetch_one(t["pmid"], t["doi"], t["server"],
                           raw_dir, text_dir)
            if r.get("ok"):
                n_ok += 1
                fok.write(json.dumps({k: v for k, v in r.items()
                                      if k not in ("full_text", "sections")},
                                     ensure_ascii=False) + "\n")
            else:
                if r.get("error") == "cloudflare_use_s3_tool":
                    n_skip_cf += 1
                else:
                    n_fail += 1
                fbad.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 5 == 0 or i == len(targets):
                print(f"  {i}/{len(targets)}  ok={n_ok} "
                      f"skipped_biorxiv_cf={n_skip_cf} fail={n_fail}",
                      flush=True)

    print(f"\nDone. ok={n_ok}  skipped(bioRxiv-CF)={n_skip_cf}  fail={n_fail}")
    print(f"text -> {text_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
