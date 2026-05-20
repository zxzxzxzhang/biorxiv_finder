"""Compute abstract embeddings for the local bioRxiv/medRxiv index.

Run this AFTER tools/build_biorxiv_index.py. It fills an embedding BLOB
column of every preprint that does not yet have one, so Step 6 can do
semantic abstract matching with zero per-query model cost.

Two columns are supported:
  - `embedding`    — stock SPECTER2 (the default; used by matcher modes
                     `rules` and `A`).
  - `embedding_ft` — a Plan-B fine-tuned bi-encoder (`--column embedding_ft
                     --model models/biencoder_ft`); used by modes `B` / `AB`.

Idempotent + resumable: only rows with <column> IS NULL are processed.
GPU-bound — run as a GPU Slurm job (see embed_index.slurm).

Usage:
    python tools/embed_index.py --db ../biorxiv.db
    python tools/embed_index.py --db ../biorxiv.db \\
        --column embedding_ft --model models/biencoder_ft
"""

from __future__ import annotations

import argparse
import logging
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biorxiv_finder import embedding  # noqa: E402

logger = logging.getLogger("embed_index")

# Column names are interpolated into SQL — restrict to a safe identifier.
_SAFE_COL = re.compile(r"^[a-z_]+$")


def _ensure_column(conn: sqlite3.Connection, column: str) -> None:
    """Add the embedding column to `preprints` if it does not exist."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(preprints)")}
    if column not in cols:
        logger.info("Adding column preprints.%s", column)
        conn.execute(f"ALTER TABLE preprints ADD COLUMN {column} BLOB")
        conn.commit()


def count_pending(conn: sqlite3.Connection, column: str) -> int:
    return conn.execute(
        f"SELECT COUNT(*) FROM preprints WHERE {column} IS NULL"
    ).fetchone()[0]


def embed_all(db_path: str, batch_size: int = 256, limit: int = 0,
              column: str = "embedding", model: str = None) -> int:
    """Embed every preprint lacking a vector in `column`. Returns count embedded."""
    if not _SAFE_COL.match(column):
        raise SystemExit(f"unsafe column name: {column!r}")

    embedder = embedding.get_embedder(model_name=model)
    if embedder is None:
        raise SystemExit("Embedding deps unavailable. Install requirements.txt.")
    logger.info("Embedding into column '%s' with model '%s'.",
                column, model or "allenai/specter2_base (stock)")

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 60000")
    _ensure_column(conn, column)

    pending = count_pending(conn, column)
    if pending == 0:
        logger.info("Nothing to do — every preprint already has a '%s'.", column)
        conn.close()
        return 0

    target = min(pending, limit) if limit else pending
    logger.info("%d preprints need '%s'; will process %d.", pending, column, target)

    done = 0
    t_start = time.time()
    while done < target:
        take = min(batch_size, target - done)
        rows = conn.execute(
            f"SELECT doi, title, abstract FROM preprints "
            f"WHERE {column} IS NULL LIMIT ?", (take,),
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
            f"UPDATE preprints SET {column} = ? WHERE doi = ?", updates,
        )
        conn.commit()

        done += len(rows)
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (target - done) / rate if rate > 0 else 0.0
        logger.info("embedded %d/%d  (%.0f/s, elapsed=%.0fs, eta=%.0fs)",
                    done, target, rate, elapsed, eta)

    conn.close()
    logger.info("Done. Embedded %d preprints in %.0fs.", done, time.time() - t_start)
    return done


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", default="biorxiv.db", help="SQLite index path")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--limit", type=int, default=0,
                   help="Embed at most N preprints this run (0 = all pending)")
    p.add_argument("--column", default="embedding",
                   help="Target BLOB column (default: embedding)")
    p.add_argument("--model", default=None,
                   help="Encoder model path/name (default: stock SPECTER2)")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    if not Path(args.db).exists():
        logger.error("DB not found: %s", args.db)
        return 1

    embed_all(args.db, batch_size=args.batch_size, limit=args.limit,
              column=args.column, model=args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
