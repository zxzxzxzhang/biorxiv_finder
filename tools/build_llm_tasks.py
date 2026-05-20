"""Build LLM-judge tasks for the rule-missed CNS articles.

Pass 1 of the zero-shot LLM rescue (Option 3). Runs in the `biorxiv` conda
env (needs SPECTER2 for Step-6 candidate retrieval). For every article the
rules MISSED, it dumps the article text + the top-K Step-6 candidate
preprints' text. tools/llm_rescue.py (env `biollmj`, Qwen3.5) then judges
each pair.

Why a separate pass: the LLM needs a newer `transformers` than SPECTER2's
`adapters` library tolerates, so retrieval (here) and LLM judging are split
across two conda envs and handed off via JSONL.

Usage (env biorxiv, GPU):
    python tools/build_llm_tasks.py <pubmed.xml.gz> --db /tmp/biorxiv.db \\
        --rules-results results_rules.jsonl --out llm_tasks.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder.parse_pubmed_xml import iter_articles          # noqa: E402
from biorxiv_finder.article_filter import filter_from_args         # noqa: E402
from biorxiv_finder.embedding import get_embedder                  # noqa: E402
from biorxiv_finder.step6_local_index import (                     # noqa: E402
    collect_candidates, _score_local_candidate,
)


# A News & Views / commentary piece describes another team's study, typically
# in the present tense ("Bushin et al. introduce ..."). Research abstracts cite
# prior work in the past tense ("Smith et al. showed ..."), so this present-
# tense reporting pattern is a precise commentary signal. Commentaries get
# matched to the very preprint they discuss — a false positive — so drop them.
_COMMENTARY_RE = re.compile(
    r"\b[A-Z][A-Za-z'-]+\s+et\s+al\.?\s+"
    r"(introduce|show|report|reveal|demonstrate|describe|present|find|"
    r"identify|propose|develop|uncover|establish|discover|characterize|"
    r"characterise|provide)\b")


def _looks_like_commentary(abstract: str) -> bool:
    return bool(_COMMENTARY_RE.search(abstract or ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="PubMed XML / .xml.gz / directory")
    ap.add_argument("--db", default="../biorxiv.db")
    ap.add_argument("--rules-results", default="results_rules.jsonl",
                    help="results.jsonl from a --matcher-mode rules run; its "
                         "miss rows define which articles to build tasks for")
    ap.add_argument("--out", default="llm_tasks.jsonl")
    ap.add_argument("--journal-preset", default="cns")
    ap.add_argument("--topk", type=int, default=5,
                    help="candidate preprints per article for the LLM to judge")
    ap.add_argument("--semantic-topk", type=int, default=200)
    args = ap.parse_args(argv)

    # ---- which PMIDs did the rules miss? ------------------------------
    missed = set()
    with open(args.rules_results, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if not d.get("found"):
                missed.add(d.get("pmid"))
    print(f"rule-missed PMIDs: {len(missed)}", flush=True)

    filt = filter_from_args(preset=args.journal_preset)
    embedder = get_embedder()
    if embedder is None:
        raise SystemExit("SPECTER2 embedder unavailable.")

    n = 0
    n_skip_noabs = 0
    n_skip_comment = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as out:
        for art in iter_articles(args.input):
            if not filt.matches(art) or art.pmid not in missed:
                continue
            # Skip abstract-less articles: the LLM would judge title-only,
            # which is unreliable — News & Views / commentary pieces (which
            # lack abstracts) get matched to the very study they discuss.
            if not (art.abstract or "").strip():
                n_skip_noabs += 1
                continue
            # Drop News & Views / commentary pieces: they get matched to the
            # preprint of the study they discuss (a false positive).
            if _looks_like_commentary(art.abstract):
                n_skip_comment += 1
                continue
            try:
                vec = embedder.encode_one(art.title, art.abstract)
            except Exception:
                vec = None
            cands, _src = collect_candidates(
                args.db, art, article_embedding=vec,
                semantic_topk=args.semantic_topk)
            scored = []
            for rec in cands:
                s = _score_local_candidate(art, rec, article_embedding=vec)
                rank = (s["abstract_similarity"]
                        if s["abstract_similarity"] is not None
                        else s["title_similarity"])
                scored.append((rank, rec))
            scored.sort(key=lambda x: x[0], reverse=True)
            top = [rec for _r, rec in scored[:args.topk]]

            out.write(json.dumps({
                "pmid": art.pmid,
                "art_title": art.title or "",
                "art_abstract": art.abstract or "",
                "candidates": [
                    {"doi": rec["doi"],
                     "title": rec.get("title") or "",
                     "abstract": rec.get("abstract") or ""}
                    for rec in top
                ],
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 100 == 0:
                out.flush()
                print(f"  {n}  ({n/(time.time()-t0):.1f}/s)", flush=True)

    print(f"\nWrote {n} task records -> {args.out} "
          f"(skipped {n_skip_noabs} abstract-less, "
          f"{n_skip_comment} commentary articles)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
