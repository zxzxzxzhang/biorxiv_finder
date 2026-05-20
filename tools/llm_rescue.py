"""Zero-shot LLM judge (Option 3) — Pass 2 of the LLM rescue.

Runs in the `biollmj` conda env (a clone of `biorxiv` with an upgraded
`transformers` for Qwen3.5). For each task from build_llm_tasks.py, it asks a
frozen instruction-tuned LLM, per candidate, whether the candidate preprint
is the same study as the article. Because the LLM is zero-shot (no task
training) it cannot overfit the PreprintToPaper distribution the way the P4
classifier and the cross-encoder (mode A) did.

A task is "rescued" by the first candidate (candidates arrive sorted by
bi-encoder similarity) the LLM answers YES on.

Usage (env biollmj, GPU):
    python tools/llm_rescue.py llm_tasks.jsonl --out llm_verdicts.jsonl \\
        --model Qwen/Qwen3.5-9B
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
_ABS_CAP = 1500          # chars of each abstract fed to the LLM
_MAX_NEW_TOKENS = 24

_PROMPT = (
    "You are deciding whether a candidate bioRxiv/medRxiv preprint is the "
    "SAME study as a published journal article (i.e. its preprint version).\n\n"
    "PUBLISHED ARTICLE\n"
    "Title: {at}\n"
    "Abstract: {aa}\n\n"
    "CANDIDATE PREPRINT\n"
    "Title: {ct}\n"
    "Abstract: {ca}\n\n"
    "Titles, author lists and abstract wording often change between a "
    "preprint and its published version, but the underlying study — its "
    "research question, methods, data and core findings — stays the same. "
    "Two different studies on a similar topic are NOT a match.\n"
    "If the PUBLISHED ARTICLE is itself a commentary, News & Views, "
    "dispatch, editorial or perspective that DISCUSSES another group's "
    "study (for example its abstract summarises what another team did, "
    "sometimes naming them as 'X et al.') rather than reporting original "
    "research, answer NO — a commentary is not the preprint of the study "
    "it discusses.\n"
    "Is the candidate preprint the same study as the published article? "
    "Answer with exactly one word: YES or NO."
)


def _is_yes(text: str) -> bool:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\b(yes|no)\b", text, re.I)
    return bool(m) and m.group(1).lower() == "yes"


def _prompt(task, cand):
    return _PROMPT.format(
        at=(task["art_title"] or "")[:300],
        aa=(task["art_abstract"] or "")[:_ABS_CAP],
        ct=(cand["title"] or "")[:300],
        ca=(cand["abstract"] or "")[:_ABS_CAP])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", help="llm_tasks.jsonl from build_llm_tasks.py")
    ap.add_argument("--out", default="llm_verdicts.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8")
             if l.strip()]
    print(f"tasks: {len(tasks)}", flush=True)

    # Flatten to one prompt per (task, candidate).
    flat = []   # (task_idx, cand_idx, prompt_text)
    for ti, t in enumerate(tasks):
        for ci, c in enumerate(t["candidates"]):
            flat.append((ti, ci, _prompt(t, c)))
    print(f"(task, candidate) pairs to judge: {len(flat)}", flush=True)

    print(f"loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="cuda")
    model.eval()
    device = model.device

    def _chat(text):
        msg = [{"role": "user", "content": text}]
        try:
            return tok.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)        # Qwen3+: disable reasoning trace
        except TypeError:
            return tok.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True)

    verdict = {}        # (task_idx, cand_idx) -> bool
    t0 = time.time()
    for i in range(0, len(flat), args.batch_size):
        chunk = flat[i:i + args.batch_size]
        prompts = [_chat(p) for _ti, _ci, p in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=_MAX_NEW_TOKENS,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = enc["input_ids"].shape[1]
        for (ti, ci, _p), row in zip(chunk, gen):
            txt = tok.decode(row[in_len:], skip_special_tokens=True)
            verdict[(ti, ci)] = _is_yes(txt)
        done = i + len(chunk)
        if done % (args.batch_size * 20) == 0 or done == len(flat):
            print(f"  {done}/{len(flat)}  ({done/(time.time()-t0):.1f}/s)",
                  flush=True)

    # Per task: first candidate (already similarity-sorted) judged YES wins.
    n_rescued = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for ti, t in enumerate(tasks):
            matched = None
            judged = []
            for ci, c in enumerate(t["candidates"]):
                y = verdict.get((ti, ci), False)
                judged.append({"doi": c["doi"], "yes": y})
                if y and matched is None:
                    matched = c["doi"]
            if matched:
                n_rescued += 1
            out.write(json.dumps({
                "pmid": t["pmid"], "matched_doi": matched, "judged": judged,
            }, ensure_ascii=False) + "\n")

    print(f"\nDone. {n_rescued}/{len(tasks)} rule-missed articles rescued "
          f"by the LLM -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
