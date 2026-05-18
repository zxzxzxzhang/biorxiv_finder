"""Fully-automated recall/precision evaluation against the PreprintToPaper set.

Ground truth: the PreprintToPaper dataset (Badalova et al., Nature Scientific
Data 2026; Zenodo record 17992421). Its "Published" subset gives known
(preprint_DOI, published_DOI) pairs — links derived from bioRxiv/Crossref
metadata, i.e. machine labels, no human annotation involved.

What this measures: Step 6's FUZZY-LAYER recall. For each gold pair we feed
the *published* article's metadata into `query_local_index` DIRECTLY —
bypassing Steps 1-3. That matters: Steps 1-3 use the same structured links
the dataset was built from, so an end-to-end run would trivially "recover"
every pair and tell us nothing. Going straight to Step 6 makes each gold pair
a real test of semantic retrieval + the decision logic.

Metrics (all automatic):
  - recall    = correct / total gold pairs
  - precision = correct / (correct + matched-to-wrong-DOI)
  - zero-candidate rate, per-source contribution, per-decision-reason
  - gold semantic rank: where the TRUE preprint sits in the global
    nearest-neighbour ranking — the recall ceiling of semantic retrieval.

Usage:
    python tools/eval_with_preprinttopaper.py PREPRINTTOPAPER.csv \\
        --db ../biorxiv.db --out eval_detail.csv --limit 2000

Needs the SPECTER2 model (GPU recommended) — see eval.slurm.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import sys
import time
import urllib.parse
from pathlib import Path

# Make `biorxiv_finder` importable when run from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.models import ArticleMeta, Author          # noqa: E402
from biorxiv_finder.embedding import get_embedder               # noqa: E402
from biorxiv_finder.index_vectors import get_vector_index       # noqa: E402
from biorxiv_finder.step6_local_index import query_local_index  # noqa: E402
from biorxiv_finder.step4_title_match import (                  # noqa: E402
    _surnames_from_epmc_authorstring,
)
from biorxiv_finder.cache import FileCache                      # noqa: E402
from biorxiv_finder.http_utils import http_get_json, HttpError  # noqa: E402

_EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# Candidate column names — auto-detect from these, or override with --col-*
# flags. Defaults to the PreprintToPaper.csv schema (Zenodo 17992421).
_COL_CANDIDATES = {
    "preprint_doi": ["biorxiv_doi", "preprint_doi", "doi", "preprint"],
    "published_doi": ["biorxiv_published_doi", "published_doi", "journal_doi",
                      "crossref_doi", "pub_doi", "publication_doi"],
    "category": ["custom_status", "category", "status", "class", "label"],
    "pub_title": ["crossref_title", "published_title", "journal_title",
                  "article_title", "pub_title", "title_published"],
    "pub_authors": ["crossref_authors", "published_authors", "journal_authors",
                    "pub_authors", "authors_published"],
    "pub_date": ["crossref_publication_date", "published_date",
                 "publication_date", "online_date", "pub_date"],
}


def _norm_doi(d: str) -> str:
    d = (d or "").strip().lower()
    for pre in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.startswith(pre):
            d = d[len(pre):]
    # drop a trailing version suffix like "v2"
    if "v" in d[-3:]:
        head, _, tail = d.rpartition("v")
        if tail.isdigit():
            d = head
    return d


def _detect_columns(header, overrides):
    cols = {}
    lower = {h.lower().strip(): h for h in header}
    for key, cands in _COL_CANDIDATES.items():
        if overrides.get(key):
            cols[key] = overrides[key]
            continue
        for c in cands:
            if c in lower:
                cols[key] = lower[c]
                break
    return cols


def _parse_year(s: str):
    s = str(s or "")
    for i in range(len(s) - 3):
        chunk = s[i:i + 4]
        if chunk.isdigit() and chunk[0] in "12":
            return int(chunk)
    return None


def _authors_from_string(s: str):
    """Build an ordered Author list (last names only) from an author string."""
    surnames = _surnames_from_epmc_authorstring(s or "")
    return [Author(last_name=sn) for sn in surnames]


# Background pool for abstract fetches. Each fetch is run here and joined with
# a HARD wall-clock timeout — `urlopen`'s socket timeout does not protect
# against a server that trickles bytes, so a future + result(timeout=) is the
# only reliable cap. A hung request leaks its worker thread but the main
# evaluation loop is never blocked.
_FETCH_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)
_FETCH_HARD_TIMEOUT = 20  # seconds, wall-clock, per DOI


def _fetch_published_abstract(doi: str, cache: FileCache):
    """Fetch the published article's abstract from EuropePMC by DOI ('' if none).

    Robust: a single slow/hung EuropePMC response can never stall the eval —
    the request is capped at _FETCH_HARD_TIMEOUT wall-clock seconds, after
    which we give up and fall back to a title-only article vector.
    """
    key = f"eval_pub_abstract:v1:{_norm_doi(doi)}"
    hit = cache.get(key)
    if hit is not None:
        return hit
    q = urllib.parse.quote(f'DOI:"{doi}"')
    url = f"{_EPMC_SEARCH}?query={q}&resultType=core&format=json&pageSize=1"

    def _do() -> str:
        data = http_get_json(url, timeout=12)
        results = (data.get("resultList") or {}).get("result") or []
        return (results[0].get("abstractText") or "").strip() if results else ""

    abstract = ""
    try:
        abstract = _FETCH_POOL.submit(_do).result(timeout=_FETCH_HARD_TIMEOUT)
    except Exception:
        abstract = ""  # timeout / HTTP error / anything -> title-only fallback
    cache.set(key, abstract, ttl_seconds=60 * 60 * 24 * 30)
    return abstract


def _gold_semantic_rank(vindex, article_vec, gold_doi: str, cap: int = 5000):
    """Rank (1-based) of the true preprint in the global semantic ranking.

    Returns the rank, or 0 if the gold DOI is not in the index, or -1 if it
    falls outside the top `cap`. Tells us whether semantic retrieval *could*
    have surfaced the true preprint at all.
    """
    if vindex is None or article_vec is None:
        return 0
    hits = vindex.topk(article_vec, k=cap)
    gold = _norm_doi(gold_doi)
    for rank, (doi, _cos) in enumerate(hits, start=1):
        if _norm_doi(doi) == gold:
            return rank
    return -1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="PreprintToPaper CSV (from Zenodo 17992421)")
    ap.add_argument("--db", default="../biorxiv.db", help="Local bioRxiv index")
    ap.add_argument("--out", default="eval_detail.csv", help="Per-pair detail CSV")
    ap.add_argument("--cache-dir", default=".biorxiv_cache")
    ap.add_argument("--limit", type=int, default=0, help="Max gold pairs (0=all)")
    ap.add_argument("--shuffle", action="store_true",
                    help="Shuffle gold pairs before applying --limit, so the "
                         "sample is representative (the dataset is ordered by "
                         "period). Uses --seed.")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for --shuffle")
    ap.add_argument("--semantic-topk", type=int, default=200)
    ap.add_argument("--published-value", default="published",
                    help="Value of the category column marking published rows")
    ap.add_argument("--no-fetch-abstracts", action="store_true",
                    help="Skip EuropePMC abstract fetch (title-only article "
                         "vectors — a conservative recall floor).")
    ap.add_argument("--gold-rank", action="store_true",
                    help="Also compute where the TRUE preprint sits in the "
                         "global semantic ranking (a diagnostic; adds one "
                         "extra full top-K scan per pair). Off by default.")
    ap.add_argument("--rank-cap", type=int, default=5000,
                    help="With --gold-rank: how deep to look for the gold "
                         "preprint's semantic rank (default 5000).")
    for key in _COL_CANDIDATES:
        ap.add_argument(f"--col-{key.replace('_', '-')}", dest=f"col_{key}",
                        default=None, help=f"Override the {key} column name")
    args = ap.parse_args(argv)

    # ---- Load dataset --------------------------------------------------
    # utf-8-sig strips a leading BOM so the first column name is clean.
    with open(args.dataset, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)
    print(f"Dataset: {args.dataset}  ({len(rows)} rows)")
    print(f"Columns: {header}")

    overrides = {k: getattr(args, f"col_{k}") for k in _COL_CANDIDATES}
    cols = _detect_columns(header, overrides)
    print(f"Detected column mapping: {cols}")
    for need in ("preprint_doi", "published_doi"):
        if need not in cols:
            print(f"ERROR: could not find the '{need}' column. "
                  f"Pass --col-{need.replace('_','-')} <name>.")
            return 2

    # ---- Build gold set (Published rows) ------------------------------
    cat_col = cols.get("category")
    gold = []
    for r in rows:
        if cat_col:
            cat = (r.get(cat_col) or "").strip().lower()
            if args.published_value.lower() not in cat:
                continue
        pre = _norm_doi(r.get(cols["preprint_doi"], ""))
        pub = r.get(cols["published_doi"], "").strip()
        if not pre or not pub:
            continue
        gold.append({
            "preprint_doi": pre,
            "published_doi": pub,
            "pub_title": r.get(cols.get("pub_title", ""), "") if cols.get("pub_title") else "",
            "pub_authors": r.get(cols.get("pub_authors", ""), "") if cols.get("pub_authors") else "",
            "pub_date": r.get(cols.get("pub_date", ""), "") if cols.get("pub_date") else "",
        })
    if args.shuffle:
        import random
        random.Random(args.seed).shuffle(gold)
    if args.limit:
        gold = gold[:args.limit]
    print(f"Gold pairs to evaluate (Published, with both DOIs): {len(gold)}")
    if not gold:
        print("ERROR: no gold pairs — check --col-category / --published-value.")
        return 2

    # ---- Load model + index ------------------------------------------
    embedder = get_embedder()
    if embedder is None:
        print("ERROR: SPECTER2 embedder unavailable (install requirements.txt).")
        return 2
    vindex = get_vector_index(args.db)
    cache = FileCache(args.cache_dir)

    # ---- Evaluate -----------------------------------------------------
    n = len(gold)
    correct = wrong = miss = zero_cand = 0
    by_source = collections.Counter()
    by_reason = collections.Counter()
    rank_in_topk = rank_indexed_total = 0
    detail_fields = [
        "outcome", "published_doi", "gold_preprint_doi", "predicted_doi",
        "decision_reason", "title_sim", "abstract_sim", "author_overlap",
        "matched_sources", "gold_semantic_rank", "n_candidates",
    ]
    t0 = time.time()
    t_enc = t_rank = t_q = 0.0
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=detail_fields)
        w.writeheader()
        for i, g in enumerate(gold, 1):
            abstract = ("" if args.no_fetch_abstracts
                        else _fetch_published_abstract(g["published_doi"], cache))
            art = ArticleMeta(
                pmid=f"eval:{g['published_doi']}",
                doi=g["published_doi"],
                title=g["pub_title"] or "",
                abstract=abstract,
                authors=_authors_from_string(g["pub_authors"]),
                year=_parse_year(g["pub_date"]),
            )
            ts = time.time()
            try:
                vec = embedder.encode_one(art.title, art.abstract)
            except Exception:
                vec = None
            t_enc += time.time() - ts

            gold_rank = 0
            if args.gold_rank:
                ts = time.time()
                gold_rank = _gold_semantic_rank(vindex, vec, g["preprint_doi"],
                                                cap=args.rank_cap)
                t_rank += time.time() - ts
                if gold_rank > 0:
                    rank_indexed_total += 1
                    if 0 < gold_rank <= args.semantic_topk:
                        rank_in_topk += 1

            ts = time.time()
            res = query_local_index(art, db_path=args.db, article_embedding=vec,
                                    semantic_topk=args.semantic_topk)
            t_q += time.time() - ts
            raw = res.raw or {}
            score = raw.get("score") or {}
            n_cand = raw.get("n_candidates", 0)
            if n_cand == 0:
                zero_cand += 1

            predicted = _norm_doi(res.biorxiv_doi or "")
            if not res.found:
                outcome = "miss"
                miss += 1
            elif predicted == g["preprint_doi"]:
                outcome = "correct"
                correct += 1
                by_reason[score.get("decision_reason", "?")] += 1
                for s in raw.get("matched_sources", []):
                    by_source[s] += 1
            else:
                outcome = "wrong"
                wrong += 1

            w.writerow({
                "outcome": outcome,
                "published_doi": g["published_doi"],
                "gold_preprint_doi": g["preprint_doi"],
                "predicted_doi": predicted,
                "decision_reason": score.get("decision_reason", ""),
                "title_sim": score.get("title_similarity", ""),
                "abstract_sim": score.get("abstract_similarity", ""),
                "author_overlap": score.get("author_overlap", ""),
                "matched_sources": "+".join(raw.get("matched_sources", [])),
                "gold_semantic_rank": gold_rank,
                "n_candidates": n_cand,
            })
            fh.flush()
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  {i}/{n}  recall={correct/i:.3f}  {i/el:.2f}/s  "
                      f"[enc {t_enc/i*1000:.0f}ms  rank {t_rank/i*1000:.0f}ms  "
                      f"query {t_q/i*1000:.0f}ms]", flush=True)

    # ---- Report -------------------------------------------------------
    found = correct + wrong
    recall = correct / n if n else 0.0
    precision = correct / found if found else 0.0
    print("\n" + "=" * 60)
    print(f"  PreprintToPaper evaluation — {n} gold pairs (fuzzy layer only)")
    print("=" * 60)
    print(f"  correct           : {correct}")
    print(f"  wrong (FP)        : {wrong}")
    print(f"  miss (not found)  : {miss}")
    print(f"  zero-candidate    : {zero_cand}")
    print(f"  RECALL            : {recall:.3f}")
    print(f"  PRECISION         : {precision:.3f}")
    if rank_indexed_total:
        print(f"  gold preprint in index        : {rank_indexed_total}/{n}")
        print(f"  gold in semantic top-{args.semantic_topk:<5}: "
              f"{rank_in_topk}/{rank_indexed_total} "
              f"({rank_in_topk/rank_indexed_total:.3f}) "
              f"<- semantic retrieval ceiling")
    print(f"  correct by source : {dict(by_source)}")
    print(f"  correct by reason : {dict(by_reason)}")
    print(f"\n  per-pair detail written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
