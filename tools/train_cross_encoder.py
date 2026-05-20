"""Step 3b: train the cross-encoder (Plan A).

A cross-encoder reads (article, candidate-preprint) JOINTLY and outputs
P(match). It is far more accurate than bi-encoder cosine for the pairwise
"is this the same paper" decision — the standard retrieve-then-rerank design.

Base: PubMedBERT. Trained on the text pairs from build_pair_dataset.py
(1 positive + N hard negatives per article). Saved as a plain Hugging Face
sequence-classification checkpoint that biorxiv_finder/cross_encoder.py loads.

Usage (GPU):
    python tools/train_cross_encoder.py pair_dataset.jsonl \\
        --out models/cross_encoder --epochs 3 --batch-size 32
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

BASE_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
MAX_TOKENS = 512


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", help="pair_dataset.jsonl from build_pair_dataset.py")
    ap.add_argument("--out", default="models/cross_encoder")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from torch.optim import AdamW
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- load + split by article (no leakage) -------------------------
    by_art = defaultdict(list)
    with open(args.pairs, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            by_art[d["article_doi"]].append(d)
    arts = list(by_art)
    random.shuffle(arts)
    n_val = max(1, int(len(arts) * args.val_frac))
    val_arts, train_arts = set(arts[:n_val]), arts[n_val:]
    train = [p for a in train_arts for p in by_art[a]]
    val = [p for a in val_arts for p in by_art[a]]
    random.shuffle(train)
    npos = sum(p["label"] for p in train)
    print(f"pairs: train={len(train)} (pos={npos}) val={len(val)}  "
          f"articles: train={len(train_arts)} val={len(val_arts)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2).to(device)
    opt = AdamW(model.parameters(), lr=args.lr)

    # Class weights — ~1 positive : N negatives.
    pos_w = max(1.0, (len(train) - npos) / max(npos, 1))
    ce = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_w], device=device))
    print(f"positive class weight: {pos_w:.1f}", flush=True)

    def batches(data):
        for s in range(0, len(data), args.batch_size):
            yield data[s:s + args.batch_size]

    def step(batch, training):
        enc = tok([p["text_a"] for p in batch],
                  [p["text_b"] for p in batch],
                  padding=True, truncation=True, max_length=MAX_TOKENS,
                  return_tensors="pt").to(device)
        labels = torch.tensor([p["label"] for p in batch], device=device)
        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            logits = model(**enc).logits
            loss = ce(logits, labels)
            if training:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        return float(loss), logits.argmax(1), labels

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        random.shuffle(train)
        model.train()
        tl = tb = 0
        for batch in batches(train):
            loss, _, _ = step(batch, True)
            tl += loss
            tb += 1
        # validation
        model.eval()
        tp = fp = fn = tn = 0
        for batch in batches(val):
            _, pred, lab = step(batch, False)
            for pr, la in zip(pred.tolist(), lab.tolist()):
                if pr == 1 and la == 1: tp += 1
                elif pr == 1 and la == 0: fp += 1
                elif pr == 0 and la == 1: fn += 1
                else: tn += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        print(f"epoch {ep}: train loss={tl/max(tb,1):.4f}  | "
              f"val precision={prec:.3f} recall={rec:.3f}  "
              f"(tp={tp} fp={fp} fn={fn} tn={tn})  {time.time()-t0:.0f}s",
              flush=True)

    outp = Path(args.out)
    outp.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(outp)
    tok.save_pretrained(outp)
    print(f"saved cross-encoder -> {outp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
