"""Step 2: fine-tune the bi-encoder (B) on preprint<->publication pairs.

SPECTER2 was trained on citation proximity, not specifically on "is this the
preprint of this published paper". This contrastively fine-tunes the
`allenai/specter2_base` encoder on PreprintToPaper pairs so a paper's
preprint and published versions land very close in vector space.

Method: in-batch InfoNCE. For a batch of B (published, preprint) pairs, each
published article's positive is its own preprint; the other B-1 preprints in
the batch are negatives (symmetric loss both directions).

The result is saved as a plain Hugging Face checkpoint — identical
architecture to specter2_base — so biorxiv_finder/embedding.py loads it with
no code path change (just a different model path).

Usage (GPU):
    python tools/train_biencoder.py ../p2p_train_abstracts.jsonl \\
        --out models/biencoder_ft --epochs 3 --batch-size 32
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

BASE_MODEL = "allenai/specter2_base"
MAX_TOKENS = 512


def _load_pairs(path):
    """Load (published_text, preprint_text) pairs with both abstracts present."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pa = (d.get("pub_abstract") or "").strip()
            ra = (d.get("preprint_abstract") or "").strip()
            if not pa or not ra:
                continue
            pub = ((d.get("pub_title") or "").strip(), pa)
            pre = ((d.get("preprint_title") or "").strip(), ra)
            pairs.append((pub, pre))
    return pairs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", help="p2p_train_abstracts.jsonl")
    ap.add_argument("--out", default="models/biencoder_ft")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    from torch.optim import AdamW
    from transformers import AutoTokenizer, AutoModel

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = _load_pairs(args.pairs)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_frac))
    val, train = pairs[:n_val], pairs[n_val:]
    print(f"pairs: {len(pairs)}  train={len(train)}  val={len(val)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(BASE_MODEL).to(device)
    sep = tok.sep_token or " "

    def encode(texts):
        """(title, abstract) list -> L2-normalized CLS embeddings (grad-enabled)."""
        joined = [f"{t}{sep}{a}" for t, a in texts]
        enc = tok(joined, padding=True, truncation=True, max_length=MAX_TOKENS,
                  return_tensors="pt").to(device)
        out = model(**enc).last_hidden_state[:, 0, :]
        return torch.nn.functional.normalize(out, p=2, dim=1)

    opt = AdamW(model.parameters(), lr=args.lr)
    ce = torch.nn.CrossEntropyLoss()

    def run_epoch(data, training):
        model.train(training)
        total, correct, seen, bn = 0.0, 0, 0, 0
        order = list(range(0, len(data), args.batch_size))
        for start in order:
            batch = data[start:start + args.batch_size]
            if len(batch) < 2:
                continue
            arts = [p[0] for p in batch]
            pres = [p[1] for p in batch]
            ctx = torch.enable_grad() if training else torch.no_grad()
            with ctx:
                A = encode(arts)
                P = encode(pres)
                logits = (A @ P.t()) / args.temp
                labels = torch.arange(len(batch), device=device)
                loss = ce(logits, labels) + ce(logits.t(), labels)
                if training:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            total += float(loss)
            correct += int((logits.argmax(1) == labels).sum())
            seen += len(batch)
            bn += 1
        return total / max(bn, 1), correct / max(seen, 1)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        random.shuffle(train)
        tr_loss, tr_acc = run_epoch(train, True)
        va_loss, va_acc = run_epoch(val, False)
        print(f"epoch {ep}: train loss={tr_loss:.4f} acc={tr_acc:.3f}  | "
              f"val loss={va_loss:.4f} in-batch-acc={va_acc:.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    outp = Path(args.out)
    outp.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(outp)
    tok.save_pretrained(outp)
    print(f"saved fine-tuned bi-encoder -> {outp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
