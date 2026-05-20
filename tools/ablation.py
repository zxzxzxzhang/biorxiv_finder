"""Step 4: ablation of the matcher modes — rules vs A vs B vs A+B.

Evaluates each mode on a PreprintToPaper sample DISJOINT from the A/B
training data, with the negative-aware design the P4 experiment taught us:

  - POSITIVE trial : article + its gold preprint in the index -> recall.
  - NEGATIVE trial : the SAME article, gold preprint EXCLUDED from the
    candidate pool (leave-one-out) -> simulates a "no-preprint" article;
    any match is a false positive. This is what catches a threshold that
    over-fires on real data (which is mostly no-preprint articles).

For the cross-encoder modes (A, AB) the accept threshold is swept so the
recall/FP trade-off is visible; rules/B have a fixed decision.

Usage (GPU):
    python tools/ablation.py PreprintToPaper.csv --db /tmp/biorxiv.db \\
        --offset 30000 --limit 2000
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

from biorxiv_finder.models import ArticleMeta                       # noqa: E402
from biorxiv_finder.embedding import get_embedder                   # noqa: E402
from biorxiv_finder.step6_local_index import query_local_index, MATCHER_MODES  # noqa: E402
from biorxiv_finder.cache import FileCache                          # noqa: E402
from eval_with_preprinttopaper import (                             # noqa: E402
    _norm_doi, _parse_year, _authors_from_string, _fetch_published_abstract,
)

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
_FT_MODEL = str(_HERE.parent / "models" / "biencoder_ft")


def _embedder(mode):
    """The article encoder for a mode (B/AB use the fine-tuned bi-encoder)."""
    if mode in ("B", "AB"):
        return get_embedder(model_name=_FT_MODEL, use_adapter=False)
    return get_embedder()


def _load_gold(path, offset, limit, published_value="published"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if published_value in (r.get("custom_status") or "").lower()]
    import random
    random.Random(0).shuffle(rows)            # same seed as training
    rows = rows[offset:offset + limit]        # slice DISJOINT from training
    gold = []
    for r in rows:
        pre = _norm_doi(r.get("biorxiv_doi", ""))
        pub = (r.get("biorxiv_published_doi") or "").strip()
        if pre and pub:
            gold.append({
                "preprint_doi": pre, "published_doi": pub,
                "pub_title": r.get("crossref_title", "") or "",
                "pub_authors": r.get("crossref_authors", "") or "",
                "pub_date": r.get("crossref_publication_date", "") or "",
            })
    return gold


def _run_mode(mode, gold, db, semantic_topk):
    """Run positive + leave-one-out negative trials for one matcher mode.

    Returns per-article records: dict(correct, pos_found, pos_doi, pos_prob,
    neg_found, neg_prob).
    """
    embedder = _embedder(mode)
    is_cross = MATCHER_MODES[mode][1]
    # threshold 0 for cross modes => always returns the argmax + its prob,
    # so the threshold can be swept offline.
    thr = 0.0 if is_cross else 0.5
    recs = []
    t0 = time.time()
    for i, g in enumerate(gold, 1):
        art = ArticleMeta(
            pmid=f"abl:{g['published_doi']}", doi=g["published_doi"],
            title=g["pub_title"], abstract=g["_abstract"],
            authors=_authors_from_string(g["pub_authors"]),
            year=_parse_year(g["pub_date"]))
        try:
            vec = embedder.encode_one(art.title, art.abstract)
        except Exception:
            vec = None

        def _score(res):
            return ((res.raw or {}).get("score") or {}).get("cross_prob", 1.0)

        pos = query_local_index(art, db_path=db, article_embedding=vec,
                                semantic_topk=semantic_topk, matcher_mode=mode,
                                cross_encoder_threshold=thr)
        neg = query_local_index(art, db_path=db, article_embedding=vec,
                                semantic_topk=semantic_topk, matcher_mode=mode,
                                cross_encoder_threshold=thr,
                                exclude_doi=g["preprint_doi"])
        recs.append({
            "pos_found": pos.found,
            "pos_doi": _norm_doi(pos.biorxiv_doi or ""),
            "pos_correct": pos.found and _norm_doi(pos.biorxiv_doi or "") == g["preprint_doi"],
            "pos_prob": _score(pos) if pos.found else 0.0,
            "neg_found": neg.found,
            "neg_prob": _score(neg) if neg.found else 0.0,
        })
        if i % 200 == 0:
            print(f"    [{mode}] {i}/{len(gold)}  ({i/(time.time()-t0):.1f}/s)",
                  flush=True)
    return recs


def _metrics(recs, thr):
    """recall / fp-rate / precision at accept threshold `thr`."""
    n = len(recs)
    tp = sum(1 for r in recs if r["pos_correct"] and r["pos_prob"] >= thr)
    wrong = sum(1 for r in recs if r["pos_found"] and not r["pos_correct"]
                and r["pos_prob"] >= thr)
    fp_neg = sum(1 for r in recs if r["neg_found"] and r["neg_prob"] >= thr)
    recall = tp / n if n else 0.0
    fp_rate = fp_neg / n if n else 0.0
    # precision at a 50/50 has-preprint / no-preprint mix.
    precision = tp / (tp + wrong + fp_neg) if (tp + wrong + fp_neg) else 1.0
    return dict(recall=recall, fp_rate=fp_rate, precision=precision,
                tp=tp, wrong=wrong, fp_neg=fp_neg, n=n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--db", default="../biorxiv.db")
    ap.add_argument("--offset", type=int, default=30000,
                    help="Skip the first N 'Published' rows (the training "
                         "slice) so the eval set is disjoint. Default 30000.")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--semantic-topk", type=int, default=200)
    ap.add_argument("--cache-dir", default=".biorxiv_cache")
    ap.add_argument("--out", default="ablation_detail.csv")
    args = ap.parse_args(argv)

    gold = _load_gold(args.dataset, args.offset, args.limit)
    print(f"eval gold pairs (disjoint from training): {len(gold)}", flush=True)

    # ---- fetch published abstracts (concurrent) -----------------------
    cache = FileCache(args.cache_dir)
    print("fetching published abstracts ...", flush=True)
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_fetch_published_abstract, g["published_doi"], cache): g
                for g in gold}
        done = 0
        for fut in cf.as_completed(futs):
            g = futs[fut]
            try:
                g["_abstract"] = fut.result()
            except Exception:
                g["_abstract"] = ""
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(gold)}", flush=True)
    with_abs = sum(1 for g in gold if g.get("_abstract"))
    print(f"  abstracts: {with_abs}/{len(gold)}", flush=True)

    # ---- run each mode ------------------------------------------------
    modes = ["rules", "A", "B", "AB"]
    results = {}
    for mode in modes:
        print(f"\n=== mode {mode} ===", flush=True)
        try:
            results[mode] = _run_mode(mode, gold, args.db, args.semantic_topk)
        except Exception as e:
            print(f"  mode {mode} FAILED: {e}", flush=True)
            results[mode] = None

    # ---- report -------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"  ABLATION — {len(gold)} disjoint eval articles")
    print("  (negative trial = gold preprint excluded => simulated no-preprint)")
    print("=" * 70)
    print(f"  {'mode':6s}{'thr':>7s}{'recall':>9s}{'FP-rate':>9s}"
          f"{'precision':>11s}")
    rows_out = []
    for mode in modes:
        recs = results.get(mode)
        if not recs:
            continue
        is_cross = MATCHER_MODES[mode][1]
        if is_cross:
            # sweep; pick the best recall at FP-rate <= 2% (rules-like).
            best = None
            for t in [x / 100 for x in range(5, 100, 5)]:
                m = _metrics(recs, t)
                if m["fp_rate"] <= 0.02 and (best is None
                                             or m["recall"] > best[1]["recall"]):
                    best = (t, m)
                rows_out.append((mode, t, m))
            if best is None:                       # nothing hits 2% -> strictest
                t = 0.95
                best = (t, _metrics(recs, t))
            t, m = best
        else:
            t, m = 0.5, _metrics(recs, 0.5)
            rows_out.append((mode, t, m))
        print(f"  {mode:6s}{t:>7.2f}{m['recall']:>9.3f}{m['fp_rate']:>9.3f}"
              f"{m['precision']:>11.3f}   (operating point)")

    # cross-mode sweep detail
    for mode in ("A", "AB"):
        recs = results.get(mode)
        if not recs:
            continue
        print(f"\n  {mode} threshold sweep:")
        for t in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
            m = _metrics(recs, t)
            print(f"    thr={t:.2f}  recall={m['recall']:.3f}  "
                  f"FP-rate={m['fp_rate']:.3f}  precision={m['precision']:.3f}")

    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "threshold", "recall", "fp_rate", "precision",
                    "tp", "wrong", "fp_neg", "n"])
        for mode, t, m in rows_out:
            w.writerow([mode, t, m["recall"], m["fp_rate"], m["precision"],
                        m["tp"], m["wrong"], m["fp_neg"], m["n"]])
    print(f"\n  sweep detail -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
