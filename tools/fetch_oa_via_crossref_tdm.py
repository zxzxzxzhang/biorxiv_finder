"""Layer-3 rescue — fetch publisher full text via CrossRef-registered TDM links.

CrossRef's `/works/{doi}` record carries a `link` field where publishers
register publicly-accessible URLs intended for text-mining. For the
Elsevier / Nature / Science articles that Unpaywall flags as is_oa but
that block our basic L3 scraper at the landing page, the TDM URL is the
sanctioned channel.

Three flavours observed in our CNS subset:
  10.1016/* (Elsevier)  -> api.elsevier.com/content/article/PII:...
                            (text/xml, full structured article)
  10.1038/* (Nature)    -> www.nature.com/articles/...pdf
                            (PDF after 303->302 redirect)
  10.1126/* (Science)   -> www.science.org/doi/pdf/...
                            (application/pdf)

All three were probed and return the actual content without auth, no
JS challenge, no Cloudflare.

For each target:
  1. /works/{doi} -> read `link`, sort by intended-application preference
     (text-mining > similarity-checking > anything with a content-type).
  2. Try each link URL in turn; first one that yields ≥1500 chars of
     extracted text wins.
  3. Parse: PDF -> pdfplumber, XML -> structured Elsevier or JATS,
            HTML -> trafilatura.

Output:
  raw   -> ../data/fulltext_raw/{pmid}/
  text  -> ../data/fulltext_text/{pmid}.json
  log   -> crossref_tdm_results.jsonl  /  crossref_tdm_failures.jsonl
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
from pathlib import Path
from typing import Optional, List, Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.http_utils import (        # noqa: E402
    configure_rate, http_get_json, HttpError, _THROTTLE,
)

_UA = ("biorxiv_finder/fulltext (research; "
       "mailto:zhangx2293@gmail.com)")
_TIMEOUT = 60


# ----------------------------------------------------------------------

def _http_get_bytes(url: str, timeout: int = _TIMEOUT,
                    extra_accept: Optional[str] = None
                    ) -> Optional[tuple[bytes, str, str]]:
    _THROTTLE.wait()
    headers = {"User-Agent": _UA, "Accept": extra_accept or "*/*"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read(80 * 1024 * 1024 + 1)
            if len(data) > 80 * 1024 * 1024:
                return None
            ct = (r.headers.get("Content-Type") or "").split(";")[0].strip()
            return data, ct, r.geturl()
    except Exception:
        return None


# ---------- format detection + parsing ----------

def _classify_fmt(content_type: str, body: bytes, url: str) -> str:
    ct = (content_type or "").lower()
    if "pdf" in ct or url.lower().endswith(".pdf") or body[:4] == b"%PDF":
        return "pdf"
    head = body.lstrip()[:200]
    if head.startswith(b"<?xml") or head.startswith(b"<article") \
            or b"<full-text-retrieval-response" in head:
        return "xml"
    if "html" in ct:
        return "html"
    return "unknown"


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
    return {"fmt": "pdf", "full_text": full, "sections": secs,
            "n_chars": len(full)}


def _parse_xml(body: bytes) -> Dict[str, Any]:
    """Handle both JATS and Elsevier's full-text-retrieval-response."""
    from lxml import etree
    root = etree.fromstring(body, parser=etree.XMLParser(recover=True))
    parts: List[str] = []
    sections: List[Dict[str, str]] = []
    # Walk all text-bearing elements with a simple title-hint heuristic.
    # Elsevier's schema uses ce:sections / ja:body etc. JATS uses <sec>.
    # The cheap way: extract <abstract>, then iterate over any element that
    # holds substantive text under a body-ish ancestor.
    for ab in root.iter():
        tag = etree.QName(ab.tag).localname.lower()
        if tag == "abstract":
            t = " ".join(x.strip() for x in ab.itertext() if x.strip())
            if t:
                parts.append(t)
                sections.append({"name": "abstract", "text": t})
            break
    # Section/paragraph extraction for both schemas.
    for sec in root.iter():
        tag = etree.QName(sec.tag).localname.lower()
        if tag not in ("sec", "section"):
            continue
        # title
        title_el = next((e for e in sec.iter()
                         if etree.QName(e.tag).localname.lower() in
                         ("title", "section-title", "label")), None)
        title = (title_el.text or "section") if title_el is not None else "section"
        text_parts = []
        for p in sec.iter():
            t = etree.QName(p.tag).localname.lower()
            if t in ("para", "p"):
                txt = " ".join(x.strip() for x in p.itertext() if x.strip())
                if txt:
                    text_parts.append(txt)
        if text_parts:
            joined = "\n".join(text_parts)
            parts.append(joined)
            sections.append({"name": title.strip()[:80], "text": joined})
    # Fallback: if no <sec> found, just grab all <p>
    if not sections or sum(len(s["text"]) for s in sections) < 1500:
        all_p = []
        for p in root.iter():
            tag = etree.QName(p.tag).localname.lower()
            if tag in ("para", "p"):
                txt = " ".join(x.strip() for x in p.itertext() if x.strip())
                if txt:
                    all_p.append(txt)
        if all_p:
            full = "\n".join(all_p)
            return {"fmt": "xml", "full_text": full,
                    "sections": [{"name": "body", "text": full}],
                    "n_chars": len(full)}
    full = "\n\n".join(parts)
    return {"fmt": "xml", "full_text": full, "sections": sections,
            "n_chars": len(full)}


def _parse_html(body: bytes) -> Dict[str, Any]:
    import trafilatura
    html = body.decode("utf-8", errors="replace")
    txt = trafilatura.extract(html, include_comments=False,
                              include_tables=True, favor_recall=True)
    return {"fmt": "html", "full_text": txt or "",
            "sections": [], "n_chars": len(txt or "")}


# ---------- CrossRef link extraction ----------

_INTENT_ORDER = ("text-mining", "syndication", "similarity-checking", "")


def _crossref_links(doi: str) -> List[Dict[str, str]]:
    """Return ordered TDM-preferred links for `doi`."""
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
    try:
        data = http_get_json(url, timeout=15, max_retries=2)
    except HttpError:
        return []
    msg = (data or {}).get("message") or {}
    links = msg.get("link") or []
    if not isinstance(links, list):
        return []
    # Sort: text-mining first, then similarity-checking, then others.
    def key(L: dict):
        ia = (L.get("intended-application") or "").lower()
        try:
            idx = _INTENT_ORDER.index(ia)
        except ValueError:
            idx = len(_INTENT_ORDER)
        return idx
    out = []
    for L in sorted(links, key=key):
        u = (L.get("URL") or "").strip()
        if not u:
            continue
        out.append({
            "url": u,
            "intent": L.get("intended-application") or "",
            "ct": L.get("content-type") or "",
        })
    return out


# ---------- per-article driver ----------

def _safe_fname(url: str, fmt: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9._-]+", "_",
                  urllib.parse.urlparse(url).path)
    base = base.strip("_") or "fetch"
    ext = {"pdf": "pdf", "xml": "xml", "html": "html"}.get(fmt, "bin")
    return f"{base[:120]}.{ext}"


def _fetch_one(pmid: str, doi: str,
               raw_dir: Path, text_dir: Path) -> Dict[str, Any]:
    links = _crossref_links(doi)
    if not links:
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": "crossref_no_links"}

    tried = []
    for L in links:
        url = L["url"]
        # Pick an Accept header that signals what we want from publisher TDM
        # endpoints — XML for Elsevier, PDF for Nature/Science.
        accept = ("application/xml, application/pdf, text/xml, "
                  "application/octet-stream, */*")
        got = _http_get_bytes(url, extra_accept=accept)
        tried.append({"url": url, "intent": L["intent"], "ok": got is not None})
        if got is None:
            continue
        body, ct, final = got
        fmt = _classify_fmt(ct, body, url)
        if fmt == "unknown":
            continue
        try:
            if fmt == "pdf":
                parsed = _parse_pdf(body)
            elif fmt == "xml":
                parsed = _parse_xml(body)
            else:
                parsed = _parse_html(body)
        except Exception as e:
            tried[-1]["parse_err"] = f"{type(e).__name__}: {e}"
            continue
        if parsed["n_chars"] < 1500:
            tried[-1]["too_short"] = parsed["n_chars"]
            continue
        raw_subdir = raw_dir / pmid
        raw_subdir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_subdir / _safe_fname(final or url, fmt)
        raw_path.write_bytes(body)
        text_dir.mkdir(parents=True, exist_ok=True)
        text_path = text_dir / f"{pmid}.json"
        rec = {"pmid": pmid, "doi": doi, "source_url": final or url,
               "intent": L["intent"], **parsed,
               "raw_path": str(raw_path)}
        text_path.write_text(json.dumps(rec, ensure_ascii=False))
        return {"pmid": pmid, "doi": doi, "ok": True,
                "intent": L["intent"], "fmt": fmt,
                "n_chars": parsed["n_chars"],
                "raw_path": str(raw_path),
                "text_path": str(text_path),
                "source_url": final or url}

    return {"pmid": pmid, "doi": doi, "ok": False,
            "error": "all_links_failed_or_too_short",
            "tried": tried}


# ----------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", default="fulltext_audit_cns.jsonl")
    ap.add_argument("--manuscripts", default="manuscript_join_cns.jsonl")
    ap.add_argument("--oa-fetch", default="fetch_oa_results.jsonl")
    ap.add_argument("--preprint", default="results_fulltext_cns_s4v3.jsonl")
    ap.add_argument("--unpaywall", default="unpaywall_oa_cns.jsonl")
    ap.add_argument("--raw-dir",
                    default="/nfs/turbo/umms-drjieliu/proj/glkb_match/"
                            "data/fulltext_raw")
    ap.add_argument("--text-dir",
                    default="/nfs/turbo/umms-drjieliu/proj/glkb_match/"
                            "data/fulltext_text")
    ap.add_argument("--results", default="crossref_tdm_results.jsonl")
    ap.add_argument("--failures", default="crossref_tdm_failures.jsonl")
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0)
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
    upw = {json.loads(l)["pmid"]: json.loads(l)
           for l in open(args.unpaywall) if l.strip()}

    # oa_url_only priority bucket
    targets = []
    for pmid, a in audit.items():
        if a["status"] == "pmc_oa":
            continue
        if (manu.get(pmid) or {}).get("has_body"):
            continue
        if (oa3.get(pmid) or {}).get("ok"):
            continue
        if (pre.get(pmid) or {}).get("found"):
            continue
        if not (upw.get(pmid) or {}).get("is_oa"):
            continue
        targets.append({"pmid": pmid, "doi": a.get("doi")})

    if args.limit:
        targets = targets[:args.limit]
    print(f"oa_url_only targets to retry via CrossRef TDM links: "
          f"{len(targets)}", flush=True)

    n_ok = n_fail = 0
    t0 = time.time()
    by_intent = {}
    by_fmt = {}
    with open(args.results, "w", encoding="utf-8") as fok, \
            open(args.failures, "w", encoding="utf-8") as fbad:
        for i, t in enumerate(targets, 1):
            r = _fetch_one(t["pmid"], t["doi"], raw_dir, text_dir)
            if r.get("ok"):
                n_ok += 1
                by_intent[r.get("intent", "?")] = \
                    by_intent.get(r.get("intent", "?"), 0) + 1
                by_fmt[r.get("fmt", "?")] = by_fmt.get(r.get("fmt", "?"), 0) + 1
                fok.write(json.dumps({k: v for k, v in r.items()
                                      if k not in ("full_text", "sections")},
                                     ensure_ascii=False) + "\n")
            else:
                n_fail += 1
                fbad.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 10 == 0 or i == len(targets):
                rate = i / max(time.time() - t0, 0.001)
                print(f"  {i}/{len(targets)}  ok={n_ok} fail={n_fail}  "
                      f"({rate:.1f}/s)", flush=True)

    print(f"\nDone. ok={n_ok}  fail={n_fail}  "
          f"({time.time()-t0:.0f}s)")
    print(f"  by intent: {by_intent}")
    print(f"  by fmt   : {by_fmt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
