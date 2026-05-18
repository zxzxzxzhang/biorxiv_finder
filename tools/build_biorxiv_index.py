"""Build a local SQLite index of bioRxiv + medRxiv preprint metadata.

This is the "direct" alternative to searching via EuropePMC: we download
the entire preprint corpus once via bioRxiv's date-range API, then build
a local SQLite database with FTS5 full-text search.

Once built, the index supports:
  - Sub-millisecond per-query author search
  - No rate limits (everything is local)
  - 100% coverage of bioRxiv/medRxiv (no third-party indexing lag)

Schema:
  preprints (
    doi PRIMARY KEY,
    server,            -- 'biorxiv' or 'medrxiv'
    title,
    authors,           -- "LastName F; LastName F; ..."
    abstract,
    date,              -- ISO YYYY-MM-DD
    category,
    published_doi      -- bioRxiv's `published` field (DOI of published version)
  )

  preprints_fts (
    title, authors, abstract  -- FTS5 tokenized
  )

Usage:
    python tools/build_biorxiv_index.py \\
        --db biorxiv.db \\
        --from 2020-01-01 \\
        --to 2026-05-31

Expected:
  - bioRxiv (2020-2026):  ~250k records, ~30 min download
  - medRxiv (2020-2026):  ~80k records,  ~10 min download

The downloader is idempotent:
  - resumes from where it left off (by date+cursor checkpoint)
  - re-runs ignore preprints already present (INSERT OR REPLACE)
  - safe to run incrementally to pick up new preprints
"""
from __future__ import annotations
import argparse
import datetime as dt
import logging
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
import urllib.error
import json
import unicodedata
from pathlib import Path
from typing import Optional, Iterator, Dict, Any, List


logger = logging.getLogger(__name__)

_BASE = "https://api.biorxiv.org/details"
_DEFAULT_UA = "biorxiv-finder/1.0 (local index builder)"


# ----------------------------------------------------------------------
# Normalize author strings consistently for FTS5 indexing.
# Mirror the article-side `_normalize_surname` (which strips ALL punctuation
# with no replacement, so "O'Brien" → "obrien").
#
# Apostrophes and hyphens get REMOVED (no space) so the surname stays one
# token: "O'Brien J" → "obrien j", "Smith-Jones K" → "smithjones k".
# Other punctuation becomes a space (preserves token boundaries).
# ----------------------------------------------------------------------
_REMOVE_NO_SPACE = __import__("re").compile(r"['\-]")
_NON_ALNUM = __import__("re").compile(r"[^a-z0-9\s;]+")
_MULTI_WS = __import__("re").compile(r"\s+")


def normalize_for_fts(s: str) -> str:
    """Lowercase + strip diacritics + delete apostrophes/hyphens + drop other punctuation.

    Designed so that the query-side `_normalize_surname` (which deletes
    all non-word chars) and the index-side normalization produce matching
    tokens. Examples:
      "O'Brien J; García M" → "obrien j; garcia m"
      "Smith-Jones K"       → "smithjones k"
    """
    if not s:
        return ""
    # Strip diacritics ("García" → "Garcia")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    # Apostrophes / hyphens: delete with no replacement (keep surname tokens whole)
    s = _REMOVE_NO_SPACE.sub("", s)
    # Other punctuation: replace with space
    s = _NON_ALNUM.sub(" ", s)
    s = _MULTI_WS.sub(" ", s).strip()
    return s


def http_get_json_with_retry(
    url: str,
    timeout: int = 30,
    max_retries: int = 3,
    backoff_base: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """Minimal stdlib GET-and-parse-JSON with exponential backoff."""
    attempt = 0
    last_err = None
    while attempt <= max_retries:
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": _DEFAULT_UA, "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429,) or 500 <= e.code < 600:
                sleep = backoff_base ** attempt
                logger.warning("HTTP %d on %s, sleeping %.1fs", e.code, url, sleep)
                time.sleep(sleep)
                attempt += 1
                continue
            raise
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            last_err = e
            sleep = backoff_base ** attempt
            logger.warning("URL error on %s: %s; sleeping %.1fs", url, e, sleep)
            time.sleep(sleep)
            attempt += 1
            continue
    raise RuntimeError(f"Giving up on {url} after {max_retries+1} attempts: {last_err}")


def iter_preprints(
    server: str,
    from_date: str,
    to_date: str,
    delay_sec: float = 1.0,
) -> Iterator[Dict[str, Any]]:
    """Yield preprint records from bioRxiv's date-range API.

    Args:
        server: 'biorxiv' or 'medrxiv'
        from_date, to_date: 'YYYY-MM-DD' (inclusive)
        delay_sec: politeness delay between paged requests

    Yields:
        Each record from the `collection` array, with fields:
        doi, title, authors, date, category, abstract, published, server, ...
    """
    cursor = 0
    while True:
        url = f"{_BASE}/{server}/{from_date}/{to_date}/{cursor}"
        logger.info("Fetching %s %s..%s cursor=%d", server, from_date, to_date, cursor)
        data = http_get_json_with_retry(url)
        if not data:
            return
        coll = data.get("collection") or []
        if not coll:
            # End of range — empty page
            return

        for rec in coll:
            if isinstance(rec, dict):
                yield rec

        # Advance by whatever page size we got — don't assume 100
        cursor += len(coll)
        time.sleep(delay_sec)


def open_db(path: Path) -> sqlite3.Connection:
    """Open a SQLite DB with WAL mode and the required schema."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    # Allow up to 60 seconds of waiting when another process holds the
    # write lock. Without this, concurrent writers crash immediately
    # with "database is locked" instead of queuing up.
    conn.execute("PRAGMA busy_timeout = 60000")
    conn.execute("PRAGMA busy_timeout = 30000")  # wait up to 30s if another writer is active
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS preprints (
            doi             TEXT PRIMARY KEY,
            server          TEXT NOT NULL,
            title           TEXT,
            authors         TEXT,
            abstract        TEXT,
            date            TEXT,
            category        TEXT,
            published_doi   TEXT,
            version         INTEGER,
            embedding       BLOB,
            inserted_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Migration: older DBs (built before SPECTER2 embeddings were added) lack
    # the `embedding` column. ALTER TABLE ADD COLUMN is cheap and idempotent
    # here — we just probe the existing columns and add it if missing. The
    # column stays NULL until tools/embed_index.py is run.
    existing_cols = {row[1] for row in cur.execute("PRAGMA table_info(preprints)")}
    if "embedding" not in existing_cols:
        logger.info("Migrating schema: adding `embedding` BLOB column to preprints")
        cur.execute("ALTER TABLE preprints ADD COLUMN embedding BLOB")

    # Useful indexes besides PK
    cur.execute("CREATE INDEX IF NOT EXISTS ix_preprints_date ON preprints(date)")
    cur.execute("CREATE INDEX IF NOT EXISTS ix_preprints_server ON preprints(server)")
    cur.execute(
        "CREATE INDEX IF NOT EXISTS ix_preprints_published ON preprints(published_doi) "
        "WHERE published_doi IS NOT NULL AND published_doi != ''"
    )

    # FTS5 virtual table over title + authors + abstract.
    # Use the porter+unicode61 tokenizer for stemming and unicode normalization.
    cur.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS preprints_fts USING fts5(
            doi UNINDEXED,
            title,
            authors,
            abstract,
            tokenize = "unicode61 remove_diacritics 2"
        )
    """)
    # Track download progress per (server, date-range, cursor)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS download_checkpoints (
            server      TEXT NOT NULL,
            from_date   TEXT NOT NULL,
            to_date     TEXT NOT NULL,
            cursor      INTEGER NOT NULL,
            completed   INTEGER NOT NULL DEFAULT 0,
            updated_at  TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (server, from_date, to_date)
        )
    """)
    conn.commit()
    return conn


def upsert_records(conn: sqlite3.Connection, records: List[Dict[str, Any]]) -> int:
    """Insert/replace a batch of preprint records. Returns count of unique DOIs.

    bioRxiv may return multiple records with the same DOI within a single page
    (different versions of the same preprint). The `preprints` table dedupes
    via PRIMARY KEY ON CONFLICT, but `preprints_fts` is content-less FTS5 —
    naive INSERT would create duplicate rows for each version. To keep FTS and
    main 1:1, we dedupe WITHIN this batch by DOI, keeping the last occurrence
    (which is typically the most recent version since bioRxiv yields versions
    in order).
    """
    if not records:
        return 0

    # Dedupe within this batch by DOI; last occurrence wins.
    by_doi: Dict[str, Dict[str, Any]] = {}
    for r in records:
        doi = (r.get("doi") or "").strip().lower()
        if not doi:
            continue
        by_doi[doi] = r

    rows = []
    fts_rows = []
    for doi, r in by_doi.items():
        authors = (r.get("authors") or "").strip()
        title = (r.get("title") or "").strip()
        abstract = (r.get("abstract") or "").strip()
        # bioRxiv `server` field is reliable
        server = (r.get("server") or "").strip().lower() or "biorxiv"
        date = (r.get("date") or "").strip()
        category = (r.get("category") or "").strip()
        published = (r.get("published") or "").strip()
        # bioRxiv uses "NA" or "" for not-yet-published
        if published.upper() in ("", "NA", "N/A"):
            published = ""
        version = r.get("version")
        try:
            version = int(version) if version is not None else None
        except (TypeError, ValueError):
            version = None

        rows.append((doi, server, title, authors, abstract, date,
                     category, published, version))
        fts_rows.append((doi, title, authors, abstract))

    if not rows:
        return 0

    cur = conn.cursor()
    cur.executemany("""
        INSERT INTO preprints
            (doi, server, title, authors, abstract, date, category,
             published_doi, version, inserted_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doi) DO UPDATE SET
            server        = excluded.server,
            title         = excluded.title,
            authors       = excluded.authors,
            abstract      = excluded.abstract,
            date          = excluded.date,
            category      = excluded.category,
            published_doi = excluded.published_doi,
            version       = excluded.version,
            -- Invalidate the cached embedding if the text it was computed
            -- from changed; embed_index.py will recompute NULL rows.
            embedding     = CASE
                WHEN preprints.title IS NOT excluded.title
                  OR preprints.abstract IS NOT excluded.abstract
                THEN NULL
                ELSE preprints.embedding
            END,
            inserted_at   = CURRENT_TIMESTAMP
    """, rows)

    # FTS update: delete and reinsert. Authors get normalized so searches
    # work regardless of apostrophes / hyphens / diacritics.
    fts_dois = [(r[0],) for r in fts_rows]
    cur.executemany("DELETE FROM preprints_fts WHERE doi = ?", fts_dois)
    fts_rows_norm = [
        (doi, title, normalize_for_fts(authors), abstract)
        for (doi, title, authors, abstract) in fts_rows
    ]
    cur.executemany(
        "INSERT INTO preprints_fts (doi, title, authors, abstract) "
        "VALUES (?, ?, ?, ?)",
        fts_rows_norm,
    )
    return len(rows)


def update_checkpoint(
    conn: sqlite3.Connection,
    server: str,
    from_date: str,
    to_date: str,
    cursor: int,
    completed: bool = False,
) -> None:
    conn.execute("""
        INSERT INTO download_checkpoints (server, from_date, to_date, cursor,
                                          completed, updated_at)
        VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(server, from_date, to_date) DO UPDATE SET
            cursor = excluded.cursor,
            completed = excluded.completed,
            updated_at = CURRENT_TIMESTAMP
    """, (server, from_date, to_date, cursor, 1 if completed else 0))
    conn.commit()


def get_checkpoint(
    conn: sqlite3.Connection,
    server: str,
    from_date: str,
    to_date: str,
) -> Optional[Dict[str, Any]]:
    cur = conn.execute(
        "SELECT cursor, completed, updated_at FROM download_checkpoints "
        "WHERE server = ? AND from_date = ? AND to_date = ?",
        (server, from_date, to_date),
    )
    row = cur.fetchone()
    if not row:
        return None
    return {"cursor": row[0], "completed": bool(row[1]), "updated_at": row[2]}


def download_to_db(
    conn: sqlite3.Connection,
    server: str,
    from_date: str,
    to_date: str,
    delay_sec: float = 1.0,
    batch_size: int = 500,
    resume: bool = True,
) -> int:
    """Download all preprints in [from_date, to_date] for `server` into DB.

    Honors checkpoint if resume=True. Returns total records inserted.
    """
    checkpoint = get_checkpoint(conn, server, from_date, to_date) if resume else None
    if checkpoint and checkpoint["completed"]:
        logger.info(
            "Range %s %s..%s already completed (last updated %s); skipping. "
            "Use --no-resume to redownload.",
            server, from_date, to_date, checkpoint["updated_at"],
        )
        return 0
    start_cursor = (checkpoint or {}).get("cursor", 0) if resume else 0
    if start_cursor > 0:
        logger.info("Resuming %s from cursor=%d", server, start_cursor)

    batch: List[Dict[str, Any]] = []
    total = 0
    cursor = start_cursor
    pages_fetched = 0
    expected_total: Optional[int] = None  # learned from messages[0].total

    def _to_int(v):
        """Coerce numeric value (int OR string-digit) to int; else None."""
        if isinstance(v, int):
            return v
        if isinstance(v, str):
            s = v.strip()
            if s.isdigit():
                return int(s)
        return None

    while True:
        url = f"{_BASE}/{server}/{from_date}/{to_date}/{cursor}"
        logger.info("Fetching %s %s..%s cursor=%d", server, from_date, to_date, cursor)
        try:
            data = http_get_json_with_retry(url)
        except Exception as e:
            logger.error("Unrecoverable error at cursor=%d: %s. Checkpoint saved; "
                         "rerun to resume.", cursor, e)
            update_checkpoint(conn, server, from_date, to_date, cursor, completed=False)
            raise

        # Learn the total from the first response. bioRxiv returns `total`
        # as a STRING (e.g. "360430"), so we accept both str-digit and int.
        # `count` is per-page (~30), do NOT use it as total.
        if expected_total is None:
            msgs = (data or {}).get("messages") or []
            if pages_fetched == 0:
                logger.info("First-page messages (diagnostic): %r", msgs)
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                n = _to_int(m.get("total"))
                if n and n > 0:
                    expected_total = n
                    logger.info("API reports total=%d for %s %s..%s",
                                n, server, from_date, to_date)
                    break

        coll = (data or {}).get("collection") or []
        if not coll:
            logger.info("  empty page at cursor=%d → end of range", cursor)
            break

        for rec in coll:
            if isinstance(rec, dict):
                batch.append(rec)

        # Flush batch
        if len(batch) >= batch_size:
            inserted = upsert_records(conn, batch)
            total += inserted
            batch = []
            conn.commit()

        cursor += len(coll)
        pages_fetched += 1
        update_checkpoint(conn, server, from_date, to_date, cursor, completed=False)

        # Progress log — show % progress when total is known
        if expected_total:
            pct = 100.0 * cursor / expected_total
            logger.info("  cursor=%d / %d  (%.1f%%, page size %d, "
                        "buffered/inserted=%d)",
                        cursor, expected_total, pct, len(coll),
                        total + len(batch))
        else:
            logger.info("  cursor=%d (page size %d, buffered/inserted=%d)",
                        cursor, len(coll), total + len(batch))

        # Early stop if we've consumed everything the API reports.
        # We still verify with an empty-page check above for safety.
        if expected_total is not None and cursor >= expected_total:
            logger.info("  reached API-reported total (%d); will check for "
                        "empty next page", expected_total)
            # Don't break here — let the next iteration confirm with empty page.
            # But to avoid unnecessary delay, skip the sleep.
            continue

        time.sleep(delay_sec)

    # Final flush
    if batch:
        total += upsert_records(conn, batch)
        conn.commit()

    update_checkpoint(conn, server, from_date, to_date, cursor, completed=True)
    logger.info("Finished %s %s..%s: %d pages fetched, %d records inserted "
                "(unique by DOI; bioRxiv reported %d total versioned records)",
                server, from_date, to_date, pages_fetched, total,
                expected_total or -1)
    return total


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", default="biorxiv.db",
                   help="Output SQLite database path (default: biorxiv.db)")
    p.add_argument("--from", dest="from_date", default="2020-01-01",
                   help="Earliest preprint date to fetch (YYYY-MM-DD, "
                        "default 2020-01-01)")
    p.add_argument("--to", dest="to_date",
                   default=dt.date.today().isoformat(),
                   help="Latest preprint date (default: today)")
    p.add_argument("--server", choices=("biorxiv", "medrxiv", "both"),
                   default="both",
                   help="Which server(s) to download (default: both)")
    p.add_argument("--delay", type=float, default=1.0,
                   help="Politeness delay between paged requests in seconds "
                        "(default: 1.0)")
    p.add_argument("--no-resume", action="store_true",
                   help="Restart from cursor=0 (ignore previous checkpoint)")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    db_path = Path(args.db)
    conn = open_db(db_path)
    logger.info("DB: %s", db_path.resolve())

    servers_to_download = (
        ["biorxiv", "medrxiv"] if args.server == "both" else [args.server]
    )

    total = 0
    t_start = time.time()
    for srv in servers_to_download:
        n = download_to_db(
            conn, srv, args.from_date, args.to_date,
            delay_sec=args.delay,
            resume=not args.no_resume,
        )
        logger.info("Downloaded %d records from %s", n, srv)
        total += n

    # Stats
    cur = conn.execute("SELECT server, COUNT(*) FROM preprints GROUP BY server")
    counts = dict(cur.fetchall())
    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info(
        "Done. Total inserted/updated this run: %d (in %.1fs)",
        total, elapsed,
    )
    logger.info(
        "Database now contains: %s",
        ", ".join(f"{k}={v}" for k, v in counts.items()) or "(empty)",
    )
    logger.info("DB size: %.1f MB",
                db_path.stat().st_size / 1024 / 1024 if db_path.exists() else 0)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())