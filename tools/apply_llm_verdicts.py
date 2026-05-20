"""Pass 3 of the LLM rescue: merge LLM verdicts into the rules results.

Takes the rules run (results_rules.jsonl) and the LLM verdicts
(llm_verdicts.jsonl), and for every rule-MISS the LLM rescued (matched_doi
set), flips that row to found — additive, never regresses below the rules.
Output: results_llm.jsonl, which can be diffed against results_rules.jsonl
with tools/compare_results.py.

Usage:
    python tools/apply_llm_verdicts.py --rules results_rules.jsonl \\
        --verdicts llm_verdicts.jsonl --db ../biorxiv.db --out results_llm.jsonl
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", default="results_rules.jsonl")
    ap.add_argument("--verdicts", default="llm_verdicts.jsonl")
    ap.add_argument("--db", default="../biorxiv.db")
    ap.add_argument("--out", default="results_llm.jsonl")
    args = ap.parse_args(argv)

    verdict = {}
    with open(args.verdicts, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("matched_doi"):
                verdict[d["pmid"]] = d["matched_doi"]
    print(f"LLM rescued: {len(verdict)} articles", flush=True)

    conn = sqlite3.connect(args.db)

    def _server(doi):
        row = conn.execute("SELECT server FROM preprints WHERE doi=?",
                            (doi,)).fetchone()
        return row[0] if row else "biorxiv"

    flipped = 0
    with open(args.rules, encoding="utf-8") as fin, \
            open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if not d.get("found") and d.get("pmid") in verdict:
                doi = verdict[d["pmid"]]
                d["found"] = True
                d["biorxiv_doi"] = doi
                d["server"] = _server(doi)
                d["matched_via"] = "llm"
                d["confidence"] = "medium"
                d.setdefault("details", {})["llm"] = {
                    "step_name": "llm", "found": True, "biorxiv_doi": doi,
                }
                flipped += 1
            fout.write(json.dumps(d, ensure_ascii=False) + "\n")
    conn.close()
    print(f"flipped {flipped} miss rows to found -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
