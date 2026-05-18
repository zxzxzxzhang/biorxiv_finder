"""Compute SPECTER2 abstract embeddings for the local bioRxiv/medRxiv index.

Run this AFTER tools/build_biorxiv_index.py. It fills the `embedding` BLOB
column of every preprint that does not yet have one, so Step 6 can do
semantic abstract matching with zero per-query model cost.

Idempotent + resumable:
  - Only rows with embedding IS NULL are processed, so re-running picks up
    exactly where it left off (or new preprints added by a later build).
  - build_biorxiv_index.py nulls the embedding whenever a preprint's title
    or abstract changes, so incremental rebuilds stay consistent.

This is GPU-bound work — run it as a GPU Slurm job (see embed_index.slurm).
On a single GPU the full ~330k corpus embeds in a few minutes.

Usage:
    python tools/embed_index.py --db ../biorxiv.db
    python tools/embed_index.py --db ../biorxiv.db --batch-size 256 --limit 1000
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import time
from pathlib import Path

# Make `biorxiv_finder` importable when run as `python tools/embed_index.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder import embedding  # noqa: E402

logger = logging.getLogger("embed_index")


def count_pending(conn: sqlite3.Connection) -> int:
    """Number of preprints still missing an embedding."""
    return conn.execute(
        "SELECT COUNT(*) FROM preprints WHERE embedding IS NULL"
    ).fetchone()[0]


def embed_all(
    db_path: str,
    batch_size: int = 256,
    limit: int = 0,
) -> int:
    """Embed every preprint lacking a vector. Returns the number embedded.

    Works in batches: each batch SELECTs `batch_size` rows still NULL, encodes
    them, writes the BLOBs back, and commits. Because the WHERE clause filters
    on `embedding IS NULL`, the just-written rows drop out of the next batch
    automatically — the loop is self-terminating and crash-safe.
    """
    embedder = embedding.get_embedder()
    if embedder is None:
        raise SystemExit(
            "Embedding deps unavailable. Install requirements.txt "
            "(torch, transformers, adapters, numpy)."
        )

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 60000")

    pending = count_pending(conn)
    if pending == 0:
        logger.info("Nothing to do — every preprint already has an embedding.")
        conn.close()
        return 0

    target = min(pending, limit) if limit else pending
    logger.info("%d preprints need embeddings; will process %d.", pending, target)

    done = 0
    t_start = time.time()
    while done < target:
        take = min(batch_size, target - done)
        rows = conn.execute(
            "SELECT doi, title, abstract FROM preprints "
            "WHERE embedding IS NULL LIMIT ?",
            (take,),
        ).fetchall()
        if not rows:
            break

        items = [(title or "", abstract or "") for (_doi, title, abstract) in rows]
        vectors = embedder.encode(items)

        updates = [
            (embedding.to_blob(vec), doi)
            for (doi, _t, _a), vec in zip(rows, vectors)
        ]
        conn.executemany(
            "UPDATE preprints SET embedding = ? WHERE doi = ?", updates,
        )
        conn.commit()

        done += len(rows)
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (target - done) / rate if rate > 0 else 0.0
        logger.info(
            "embedded %d/%d  (%.0f/s, elapsed=%.0fs, eta=%.0fs)",
            done, target, rate, elapsed, eta,
        )

    conn.close()
    logger.info("Done. Embedded %d preprints in %.0fs.", done, time.time() - t_start)
    return done


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", default="biorxiv.db",
                   help="SQLite index path (default: biorxiv.db)")
    p.add_argument("--batch-size", type=int, default=256,
                   help="Rows fetched/encoded/written per commit (default: 256)")
    p.add_argument("--limit", type=int, default=0,
                   help="Embed at most N preprints this run (0 = all pending)")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if not Path(args.db).exists():
        logger.error("DB not found: %s", args.db)
        return 1

    embed_all(args.db, batch_size=args.batch_size, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
