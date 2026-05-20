"""Layer 3 — fetch the OA URLs from Layer 2 and extract text.

For each article in `unpaywall_oa_cns.jsonl` with is_oa=True, download
the OA copy (prefer `url_for_pdf`, fall back to `oa_url` / landing page)
and extract plain text via a format-dispatched parser:
  * application/pdf  -> pdfplumber  (page-by-page text)
  * application/xml / +xml  -> JATS XML parse (sections via lxml)
  * text/html        -> trafilatura (publisher article body, drops nav)

Raw downloads land in `../data/fulltext_raw/{pmid}/...`. Extracted text
lands in `../data/fulltext_text/{pmid}.json` with shape:
    {pmid, doi, source_url, fmt, n_chars, full_text, sections}

Failures (HTTP error, paywall HTML, unparseable PDF) are recorded in
`fetch_failures.jsonl` for triage.

Usage:
    python tools/fetch_oa_fulltext.py \\
        --input unpaywall_oa_cns.jsonl \\
        --raw-dir ../data/fulltext_raw \\
        --text-dir ../data/fulltext_text \\
        --rate 3 --workers 1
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

from biorxiv_finder.http_utils import configure_rate, _THROTTLE   # noqa: E402

_UA = ("biorxiv_finder/fulltext (research; "
       "mailto:zhangx2293@gmail.com)")
_TIMEOUT = 60
_MAX_BYTES = 80 * 1024 * 1024     # 80 MB sanity cap


def _http_get_bytes(url: str, timeout: int = _TIMEOUT
                    ) -> Optional[tuple[bytes, str, str]]:
    """Download `url`. Returns (body_bytes, content_type, final_url) or
    None on HTTP error / oversize. Uses the global token-bucket throttle.
    """
    _THROTTLE.wait()
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ct = (r.headers.get("Content-Type") or "").split(";")[0].strip()
            data = r.read(_MAX_BYTES + 1)
            if len(data) > _MAX_BYTES:
                return None
            return data, ct, r.geturl()
    except Exception as e:
        # Network / HTTPError / SSL — fold into None; the caller decides
        # whether to log as failure.
        return None


def _classify_fmt(content_type: str, body: bytes, url: str) -> str:
    ct = (content_type or "").lower()
    if "pdf" in ct or url.lower().endswith(".pdf") or body[:4] == b"%PDF":
        return "pdf"
    if "xml" in ct or body.lstrip()[:5] in (b"<?xml", b"<arti"):
        return "xml"
    if "html" in ct:
        return "html"
    return "unknown"


# ---------------------------------------------------------------- parsers

def _parse_pdf(body: bytes) -> Dict[str, Any]:
    import pdfplumber
    sections: List[Dict[str, str]] = []
    parts: List[str] = []
    with pdfplumber.open(io.BytesIO(body)) as pdf:
        for i, page in enumerate(pdf.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                parts.append(txt)
                sections.append({"name": f"page_{i+1}", "text": txt})
    full = "\n\n".join(parts)
    return {"fmt": "pdf", "full_text": full, "sections": sections,
            "n_chars": len(full)}


def _parse_jats(body: bytes) -> Dict[str, Any]:
    from lxml import etree
    root = etree.fromstring(body, parser=etree.XMLParser(recover=True))
    # JATS sections: <article>/<body>/<sec>/<title>...<p>... Plus front/abstract.
    ns_strip = etree.XSLT(etree.XML(
        b'<xsl:stylesheet version="1.0" xmlns:xsl='
        b'"http://www.w3.org/1999/XSL/Transform">'
        b'<xsl:template match="@*|node()">'
        b'  <xsl:copy><xsl:apply-templates select="@*|node()"/></xsl:copy>'
        b'</xsl:template></xsl:stylesheet>'))
    sections: List[Dict[str, str]] = []
    parts: List[str] = []
    # Abstract
    for ab in root.iter("abstract"):
        txt = " ".join(t.strip() for t in ab.itertext() if t.strip())
        if txt:
            parts.append(txt)
            sections.append({"name": "abstract", "text": txt})
    # Body sections
    body_el = root.find(".//body")
    if body_el is not None:
        for sec in body_el.iter("sec"):
            title_el = sec.find("title")
            title = (title_el.text or "section") if title_el is not None else "section"
            paras = []
            for p in sec.findall("p"):
                t = " ".join(x.strip() for x in p.itertext() if x.strip())
                if t:
                    paras.append(t)
            if paras:
                joined = "\n".join(paras)
                parts.append(joined)
                sections.append({"name": title.strip()[:80], "text": joined})
    full = "\n\n".join(parts)
    return {"fmt": "jats_xml", "full_text": full, "sections": sections,
            "n_chars": len(full)}


def _parse_html(body: bytes) -> Dict[str, Any]:
    import trafilatura
    html = body.decode("utf-8", errors="replace")
    extracted = trafilatura.extract(html, include_comments=False,
                                    include_tables=True, favor_recall=True)
    if not extracted:
        return {"fmt": "html", "full_text": "", "sections": [], "n_chars": 0}
    return {"fmt": "html", "full_text": extracted, "sections": [],
            "n_chars": len(extracted)}


# ---------------------------------------------------------------- driver

def _safe_filename(url: str, fmt: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9._-]+", "_", urllib.parse.urlparse(url).path)
    base = base.strip("_") or "fetch"
    ext = {"pdf": "pdf", "xml": "xml", "html": "html"}.get(fmt, "bin")
    return f"{base[:120]}.{ext}"


def _fetch_one(row: Dict[str, Any], raw_dir: Path, text_dir: Path
               ) -> Dict[str, Any]:
    pmid = row["pmid"]
    doi = row.get("doi") or ""
    candidate_urls = [u for u in
                      (row.get("url_for_pdf"),
                       row.get("oa_url"),
                       row.get("url_for_landing"))
                      if u]
    if not candidate_urls:
        return {"pmid": pmid, "doi": doi, "ok": False,
                "error": "no_oa_url"}

    pmid_raw = raw_dir / pmid
    pmid_raw.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    last_err = ""
    for url in candidate_urls:
        got = _http_get_bytes(url)
        if got is None:
            last_err = f"fetch_failed: {url}"
            continue
        body, ct, final = got
        fmt = _classify_fmt(ct, body, url)
        if fmt == "unknown":
            last_err = f"unknown_format ct={ct} url={url}"
            continue
        raw_path = pmid_raw / _safe_filename(final or url, fmt)
        raw_path.write_bytes(body)
        try:
            if fmt == "pdf":
                parsed = _parse_pdf(body)
            elif fmt == "xml":
                parsed = _parse_jats(body)
            else:
                parsed = _parse_html(body)
        except Exception as e:
            last_err = f"parse_failed[{fmt}] {type(e).__name__}: {e}"
            continue
        if parsed["n_chars"] < 1500:
            # Anything under ~1500 chars is probably a paywall splash / login
            # page, not the article body. Try the next URL.
            last_err = f"too_short[{fmt}] {parsed['n_chars']} chars"
            continue
        text_path = text_dir / f"{pmid}.json"
        text_path.write_text(json.dumps({
            "pmid": pmid, "doi": doi, "source_url": final or url,
            "host_type": row.get("host_type"),
            "license": row.get("license"),
            "version": row.get("version"),
            **parsed,
        }, ensure_ascii=False))
        return {"pmid": pmid, "doi": doi, "ok": True,
                "fmt": parsed["fmt"], "n_chars": parsed["n_chars"],
                "raw_path": str(raw_path), "text_path": str(text_path),
                "source_url": final or url}

    return {"pmid": pmid, "doi": doi, "ok": False,
            "error": last_err or "all_candidates_failed"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="unpaywall_oa_cns.jsonl")
    ap.add_argument("--raw-dir",
                    default="/nfs/turbo/umms-drjieliu/proj/glkb_match/"
                            "data/fulltext_raw")
    ap.add_argument("--text-dir",
                    default="/nfs/turbo/umms-drjieliu/proj/glkb_match/"
                            "data/fulltext_text")
    ap.add_argument("--results", default="fetch_oa_results.jsonl")
    ap.add_argument("--failures", default="fetch_failures.jsonl")
    ap.add_argument("--rate", type=float, default=3.0,
                    help="global requests/sec (polite to publishers)")
    args = ap.parse_args(argv)

    configure_rate(args.rate)
    raw_dir = Path(args.raw_dir).resolve()
    text_dir = Path(args.text_dir).resolve()

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    targets = [r for r in rows if r.get("ok") and r.get("is_oa")]
    print(f"OA candidates from Unpaywall: {len(targets):,} "
          f"(of {len(rows):,} rows)", flush=True)

    n_ok = n_fail = 0
    t0 = time.time()
    with open(args.results, "w", encoding="utf-8") as fok, \
            open(args.failures, "w", encoding="utf-8") as fbad:
        for i, row in enumerate(targets, 1):
            r = _fetch_one(row, raw_dir, text_dir)
            if r["ok"]:
                n_ok += 1
                fok.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                n_fail += 1
                fbad.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 10 == 0 or i == len(targets):
                rate = i / max(time.time() - t0, 0.001)
                print(f"  {i}/{len(targets)}  ok={n_ok} fail={n_fail}  "
                      f"({rate:.1f}/s)", flush=True)

    print(f"\nDone. ok={n_ok}  fail={n_fail}")
    print(f"raw -> {raw_dir}")
    print(f"text-> {text_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
