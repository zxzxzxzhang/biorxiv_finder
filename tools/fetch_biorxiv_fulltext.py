"""Fetch bioRxiv / medRxiv full-text JATS XML for a set of DOIs.

Two channels — both are documented bioRxiv endpoints; neither is a
work-around for the website's Cloudflare protection.

  --mode tdm
      Calls api.biorxiv.org/details to read the `jatsxml` URL, then
      HTTP-GETs that URL. As of writing (May 2026) www.biorxiv.org is
      fronted by Cloudflare's bot-challenge, so this path returns the
      "Just a moment..." HTML for headless clients. Kept here for
      completeness and so the failure is documented in your logs.

  --mode s3
      Pulls the per-preprint .meca package from
      `s3://biorxiv-src-monthly/` (Current_Content / Back_Content). This
      is bioRxiv's official TDM channel. The bucket is requester-pays:
      needs valid AWS credentials. Each .meca is a ZIP containing JATS
      XML + figures.

Output:
  ../data/biorxiv_xml/{pmid}/{doi-flat}.xml        (JATS XML)
  ../data/biorxiv_xml/{pmid}/{doi-flat}.meca       (raw S3 package, mode s3 only)
  biorxiv_fetch_results.jsonl     (or --out)

Usage:
  python tools/fetch_biorxiv_fulltext.py --mode tdm --limit 3
  python tools/fetch_biorxiv_fulltext.py --mode s3 --limit 3
  python tools/fetch_biorxiv_fulltext.py --mode s3                  # all 38
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.http_utils import (        # noqa: E402
    configure_rate, http_get_json, http_get_text, HttpError, _THROTTLE,
)

_UA = ("biorxiv_finder/fulltext (research; "
       "mailto:zhangx2293@gmail.com)")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _collect_targets(audit_path: str, manu_path: str, oa3_path: str,
                     pre_path: str) -> List[Dict[str, Any]]:
    """Return [{pmid, doi, server}] for non-OA articles with a bioRxiv /
    medRxiv preprint match and no on-disk fulltext yet."""
    audit = {json.loads(l)["pmid"]: json.loads(l)
             for l in open(audit_path) if l.strip()}
    manu = {json.loads(l)["pmid"]: json.loads(l)
            for l in open(manu_path) if l.strip()}
    oa3 = {json.loads(l)["pmid"]: json.loads(l)
           for l in open(oa3_path) if l.strip()}
    pre = {json.loads(l)["pmid"]: json.loads(l)
           for l in open(pre_path) if l.strip()}
    out = []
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
        if p.get("server") not in ("biorxiv", "medrxiv"):
            continue
        out.append({"pmid": pmid, "doi": p["biorxiv_doi"], "server": p["server"]})
    return out


def _flat_doi(doi: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", doi.strip("/").lower())


def _details_json(doi: str, server: str) -> Optional[Dict[str, Any]]:
    """Pull the bioRxiv/medRxiv details record for one DOI.

    NB: the bioRxiv API requires the slash in the DOI to be a raw `/`, not
    URL-encoded. `urllib.parse.quote(safe='/')` keeps it literal.
    """
    url = (f"https://api.biorxiv.org/details/{server}/"
           f"{urllib.parse.quote(doi, safe='/')}")
    try:
        data = http_get_json(url, timeout=15, max_retries=2)
    except HttpError:
        return None
    coll = (data or {}).get("collection") or []
    return coll[0] if coll else None


# ----------------------------------------------------------------------
# mode tdm — try the bioRxiv-provided jatsxml URL directly
# ----------------------------------------------------------------------

def _fetch_tdm(target: Dict[str, Any], outdir: Path) -> Dict[str, Any]:
    pmid = target["pmid"]; doi = target["doi"]; srv = target["server"]
    rec = _details_json(doi, srv)
    if not rec:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "tdm",
                "ok": False, "error": "details_api_miss"}
    jurl = (rec.get("jatsxml") or "").strip()
    if not jurl:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "tdm",
                "ok": False, "error": "no_jatsxml_in_details"}
    # plain HTTP fetch on the jatsxml URL; expected to hit Cloudflare
    _THROTTLE.wait()
    req = urllib.request.Request(jurl, headers={
        "User-Agent": _UA, "Accept": "application/xml, text/xml, */*"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            ct = (r.headers.get("Content-Type") or "").split(";")[0].strip()
            body = r.read(50 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as e:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "tdm",
                "ok": False,
                "error": f"http_{e.code}",
                "jatsxml_url": jurl,
                "note": ("bioRxiv www host is Cloudflare-fronted; "
                         "use --mode s3 for the TDM channel")
                if e.code == 403 else None}
    except Exception as e:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "tdm",
                "ok": False, "error": f"{type(e).__name__}: {e}",
                "jatsxml_url": jurl}

    # Check substance — Cloudflare's challenge page starts with <!DOCTYPE html>
    # and includes "Just a moment..." in <title>. Real JATS starts with <?xml
    # and contains <article>.
    if body[:5] != b"<?xml" or b"<article" not in body[:5000]:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "tdm",
                "ok": False,
                "error": "cloudflare_challenge_returned",
                "jatsxml_url": jurl,
                "body_first_80": body[:80].decode("latin1", errors="replace")}

    pmid_dir = outdir / pmid
    pmid_dir.mkdir(parents=True, exist_ok=True)
    xml_path = pmid_dir / f"{_flat_doi(doi)}.xml"
    xml_path.write_bytes(body)
    return {"pmid": pmid, "doi": doi, "server": srv, "mode": "tdm",
            "ok": True, "xml_path": str(xml_path),
            "n_bytes": len(body)}


# ----------------------------------------------------------------------
# mode s3 — pull the .meca package from s3://biorxiv-src-monthly/
# ----------------------------------------------------------------------

def _doi_to_filename(doi: str) -> str:
    """bioRxiv stores files as `<doi-suffix>.meca` (period-separated).
    e.g. doi 10.1101/2024.04.04.588209 -> 2024.04.04.588209.meca"""
    suffix = doi.strip().split("/", 1)[-1]
    return f"{suffix}.meca"


def _doi_month_prefix(doi: str, date_str: Optional[str]) -> Optional[str]:
    """Best guess at which monthly subdir contains this DOI.

    The DOI suffix is YYYY.MM.DD.NNNNNN; the meta `date` field is YYYY-MM-DD
    (preprint posting date). bioRxiv groups packages by posting month under
    Current_Content/<Month_YYYY>/. Returns 'Month_YYYY' or None if neither
    source has a date.
    """
    months = ("January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December")
    # try the date field first
    if date_str and len(date_str) >= 7 and date_str[4] == "-":
        try:
            y, m = int(date_str[:4]), int(date_str[5:7])
            return f"{months[m-1]}_{y}"
        except Exception:
            pass
    # fall back to the DOI suffix
    m = re.match(r"10\.1101/(\d{4})\.(\d{2})\.\d{2}\.", doi.strip())
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        return f"{months[mo-1]}_{y}"
    return None


def _s3_get(s3, bucket: str, key: str) -> Optional[bytes]:
    try:
        r = s3.get_object(Bucket=bucket, Key=key,
                          RequestPayer="requester")
    except Exception as e:
        return None
    body = r["Body"].read()
    return body


def _fetch_s3(target: Dict[str, Any], outdir: Path, s3, bucket: str
              ) -> Dict[str, Any]:
    pmid = target["pmid"]; doi = target["doi"]; srv = target["server"]
    # Need posting date to pick the monthly prefix
    rec = _details_json(doi, srv)
    date_str = (rec or {}).get("date")
    month = _doi_month_prefix(doi, date_str)
    if not month:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "s3",
                "ok": False, "error": "could_not_derive_month"}

    fname = _doi_to_filename(doi)
    # Try Current_Content first, then Back_Content.
    candidates = [f"Current_Content/{month}/{fname}",
                  f"Back_Content/{month}/{fname}"]
    body = None; key_used = None
    for k in candidates:
        body = _s3_get(s3, bucket, k)
        if body is not None:
            key_used = k
            break
    if body is None:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "s3",
                "ok": False, "error": "meca_not_found",
                "tried": candidates}

    pmid_dir = outdir / pmid
    pmid_dir.mkdir(parents=True, exist_ok=True)
    meca_path = pmid_dir / fname
    meca_path.write_bytes(body)

    # .meca is a ZIP; pull out the first .xml that looks like JATS.
    xml_bytes = None
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            for name in zf.namelist():
                if name.endswith(".xml"):
                    data = zf.read(name)
                    if b"<article" in data[:5000]:
                        xml_bytes = data
                        break
    except Exception as e:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "s3",
                "ok": False,
                "error": f"meca_unzip_failed: {type(e).__name__}: {e}",
                "meca_path": str(meca_path)}

    if not xml_bytes:
        return {"pmid": pmid, "doi": doi, "server": srv, "mode": "s3",
                "ok": False, "error": "no_jats_in_meca",
                "meca_path": str(meca_path)}

    xml_path = pmid_dir / f"{_flat_doi(doi)}.xml"
    xml_path.write_bytes(xml_bytes)
    return {"pmid": pmid, "doi": doi, "server": srv, "mode": "s3",
            "ok": True,
            "s3_key": f"s3://{bucket}/{key_used}",
            "meca_path": str(meca_path), "xml_path": str(xml_path),
            "n_bytes": len(xml_bytes)}


def _make_s3_client():
    import boto3
    from botocore.exceptions import NoCredentialsError, ClientError
    try:
        c = boto3.client("s3")
        # quick credentials probe
        c.list_buckets()
        return c, None
    except NoCredentialsError:
        return None, ("NoCredentialsError — configure AWS first.\n"
                      "  Either set env vars AWS_ACCESS_KEY_ID + "
                      "AWS_SECRET_ACCESS_KEY (+ AWS_SESSION_TOKEN if SSO),\n"
                      "  or run `aws configure` once.\n"
                      "  bioRxiv's biorxiv-src-monthly bucket is "
                      "requester-pays, so anonymous access doesn't work.")
    except ClientError as e:
        return None, f"AWS ClientError on list_buckets: {e}"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["tdm", "s3"], required=True)
    ap.add_argument("--audit", default="fulltext_audit_cns.jsonl")
    ap.add_argument("--manuscripts", default="manuscript_join_cns.jsonl")
    ap.add_argument("--oa-fetch", default="fetch_oa_results.jsonl")
    ap.add_argument("--preprint", default="results_fulltext_cns_s4v3.jsonl")
    ap.add_argument("--out-dir",
                    default="/nfs/turbo/umms-drjieliu/proj/glkb_match/"
                            "data/biorxiv_xml")
    ap.add_argument("--out", default="biorxiv_fetch_results.jsonl")
    ap.add_argument("--bucket", default="biorxiv-src-monthly")
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N targets (0 = no limit)")
    args = ap.parse_args(argv)

    configure_rate(args.rate)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = _collect_targets(args.audit, args.manuscripts,
                               args.oa_fetch, args.preprint)
    if args.limit:
        targets = targets[:args.limit]
    print(f"bioRxiv/medRxiv targets to fetch: {len(targets)}", flush=True)

    if args.mode == "s3":
        s3, err = _make_s3_client()
        if s3 is None:
            print(f"\nFATAL — cannot use S3 mode:\n{err}\n", flush=True)
            return 2
        print(f"S3 client OK; bucket={args.bucket} (requester-pays)",
              flush=True)

    n_ok = n_fail = 0; t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as fout:
        for i, t in enumerate(targets, 1):
            if args.mode == "tdm":
                r = _fetch_tdm(t, out_dir)
            else:
                r = _fetch_s3(t, out_dir, s3, args.bucket)
            (n_ok if r.get("ok") else n_fail).__class__  # noqa
            if r.get("ok"):
                n_ok += 1
            else:
                n_fail += 1
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 5 == 0 or i == len(targets):
                print(f"  {i}/{len(targets)} ok={n_ok} fail={n_fail}",
                      flush=True)

    print(f"\nDone. ok={n_ok}  fail={n_fail}  ({time.time()-t0:.0f}s)")
    print(f"output -> {args.out}")
    print(f"files  -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
