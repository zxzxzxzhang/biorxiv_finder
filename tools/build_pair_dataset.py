"""Step 3a: build the cross-encoder (A) training set — (article, candidate)
text pairs with match labels.

A cross-encoder reads the article and a candidate preprint JOINTLY, so it
needs (text_a, text_b, label) triples with HARD negatives — candidates that
are semantically close but not the same paper.

Sources (no GPU needed — pure join):
  - p2p_train_abstracts.jsonl : article text (published side) + the gold
    preprint's text.
  - matcher_features.csv      : per article, the candidate pool the real
    retriever surfaced, with labels + abstract_sim — the label-0 rows are
    exactly the hard negatives we want.
  - biorxiv.db                : text of the negative candidate preprints.

Per article we emit 1 positive + N negatives (the hardest by abstract_sim,
plus a few sampled for range).

Usage:
    python tools/build_pair_dataset.py \\
        --abstracts ../p2p_train_abstracts.jsonl \\
        --features matcher_features.csv --db ../biorxiv.db \\
        --out pair_dataset.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

_MAXLEN = 2000  # cap stored text; the tokenizer truncates to 512 tokens anyway


def _text(title: str, abstract: str) -> str:
    t = ((title or "").strip() + ". " + (abstract or "").strip()).strip()
    return t[:_MAXLEN]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--abstracts", default="../p2p_train_abstracts.jsonl")
    ap.add_argument("--features", default="matcher_features.csv")
    ap.add_argument("--db", default="../biorxiv.db")
    ap.add_argument("--out", default="pair_dataset.jsonl")
    ap.add_argument("--hard-neg", type=int, default=8, help="hardest negatives/article")
    ap.add_argument("--rand-neg", type=int, default=4, help="sampled negatives/article")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)

    # ---- article + gold-preprint text, keyed by preprint DOI -----------
    art = {}
    with open(args.abstracts, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not (d.get("pub_abstract") or "").strip():
                continue
            art[d["preprint_doi"]] = {
                "article": _text(d.get("pub_title"), d.get("pub_abstract")),
                "gold": _text(d.get("preprint_title"), d.get("preprint_abstract")),
            }
    print(f"articles with text: {len(art)}", flush=True)

    # ---- candidate pools from matcher_features.csv ---------------------
    pools = defaultdict(list)   # gold_doi -> [(cand_doi, label, abstract_sim)]
    with open(args.features, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                a = float(r["abstract_sim"]) if r["abstract_sim"] else 0.0
            except ValueError:
                a = 0.0
            pools[r["gold_doi"]].append((r["cand_doi"], int(r["label"]), a))

    # ---- pick negatives, collect the DOIs whose text we must fetch -----
    plan = []        # (gold_doi, [neg_doi, ...])
    need = set()
    for gold_doi, cands in pools.items():
        if gold_doi not in art:
            continue
        negs = [(c, a) for (c, lab, a) in cands if lab == 0
                and c != gold_doi]
        if not negs:
            continue
        negs.sort(key=lambda x: x[1], reverse=True)
        chosen = negs[:args.hard_neg]
        rest = negs[args.hard_neg:]
        if rest:
            chosen += rng.sample(rest, min(args.rand_neg, len(rest)))
        doi_list = [c for c, _ in chosen]
        plan.append((gold_doi, doi_list))
        need.update(doi_list)
    print(f"articles usable: {len(plan)}  negative preprints to fetch: {len(need)}",
          flush=True)

    # ---- fetch negative-candidate text from the index ------------------
    text_of = {}
    conn = sqlite3.connect(args.db)
    need_list = list(need)
    for i in range(0, len(need_list), 800):
        chunk = need_list[i:i + 800]
        ph = ",".join("?" * len(chunk))
        for doi, title, abstract in conn.execute(
            f"SELECT doi, title, abstract FROM preprints WHERE doi IN ({ph})",
            chunk,
        ):
            text_of[doi] = _text(title, abstract)
    conn.close()
    print(f"fetched text for {len(text_of)}/{len(need)} negatives", flush=True)

    # ---- emit pairs ----------------------------------------------------
    n_pos = n_neg = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for gold_doi, neg_dois in plan:
            a = art[gold_doi]
            out.write(json.dumps({
                "text_a": a["article"], "text_b": a["gold"],
                "label": 1, "article_doi": gold_doi, "cand_doi": gold_doi,
            }, ensure_ascii=False) + "\n")
            n_pos += 1
            for nd in neg_dois:
                tb = text_of.get(nd)
                if not tb:
                    continue
                out.write(json.dumps({
                    "text_a": a["article"], "text_b": tb,
                    "label": 0, "article_doi": gold_doi, "cand_doi": nd,
                }, ensure_ascii=False) + "\n")
                n_neg += 1
    print(f"\nDone. {n_pos} positive + {n_neg} negative pairs -> {args.out}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
