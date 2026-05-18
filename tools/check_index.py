"""Sanity-check the local bioRxiv/medRxiv SQLite index.

Run this any time — including DURING the download — to verify data quality.
Opens the DB in read-only mode so it won't block the writer.

What it checks:
  1. Record counts per server (vs API-reported total)
  2. Date range coverage per server
  3. Field completeness (NULL / empty title, authors, abstract, date)
  4. DOI prefix distribution (10.1101/ vs 10.64898/)
  5. Year-by-year posting distribution (should look like a growth curve)
  6. 5 most recent records — manual eyeball
  7. FTS5 index consistency (preprints vs preprints_fts count match)
  8. Sample FTS author search (proves search actually works)
  9. Download checkpoint state (where each range stands)
 10. Sanity flags (empty DOIs, weird dates, etc.)

Usage:
    python tools/check_index.py --db /path/to/biorxiv.db
    python tools/check_index.py --db biorxiv.db --sample-author Smith
"""
from __future__ import annotations
import argparse
import sqlite3
import sys
from pathlib import Path


def open_ro(db_path: str) -> sqlite3.Connection:
    """Open SQLite in read-only mode (won't block the writer)."""
    uri = f"file:{db_path}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def section(title: str) -> None:
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


def fmt_n(n) -> str:
    return f"{n:>12,d}" if isinstance(n, int) else f"{n:>12}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="biorxiv.db",
                   help="Path to SQLite index (default: biorxiv.db)")
    p.add_argument("--sample-author", default="Jumper",
                   help="Surname for the sample FTS search (default: Jumper)")
    args = p.parse_args(argv)

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"DB not found: {db_path}", file=sys.stderr)
        return 2
    print(f"DB:   {db_path.resolve()}")
    print(f"Size: {db_path.stat().st_size / 1024 / 1024:.1f} MB")

    conn = open_ro(str(db_path))
    conn.row_factory = sqlite3.Row

    # --------------------------------------------------------------
    # 1. Total counts
    # --------------------------------------------------------------
    section("1. Record counts by server")
    cur = conn.execute(
        "SELECT server, COUNT(*) AS n FROM preprints GROUP BY server ORDER BY n DESC"
    )
    total = 0
    for r in cur:
        print(f"  {r['server']:12s}  {r['n']:>12,d}")
        total += r["n"]
    print(f"  {'TOTAL':12s}  {total:>12,d}")

    # --------------------------------------------------------------
    # 2. Date coverage
    # --------------------------------------------------------------
    section("2. Date coverage per server")
    print(f"  {'server':12s}  {'earliest':12s}  {'latest':12s}  {'unique days':>12s}")
    cur = conn.execute("""
        SELECT server,
               MIN(NULLIF(date, '')) AS min_date,
               MAX(NULLIF(date, '')) AS max_date,
               COUNT(DISTINCT date) AS n_days
        FROM preprints
        GROUP BY server
    """)
    for r in cur:
        print(f"  {r['server']:12s}  "
              f"{r['min_date'] or '?':12s}  "
              f"{r['max_date'] or '?':12s}  "
              f"{r['n_days']:>12,d}")

    # --------------------------------------------------------------
    # 3. Field completeness
    # --------------------------------------------------------------
    section("3. Field completeness (records missing each field)")
    r = conn.execute("""
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN doi IS NULL OR doi='' THEN 1 ELSE 0 END) AS missing_doi,
            SUM(CASE WHEN title IS NULL OR title='' THEN 1 ELSE 0 END) AS missing_title,
            SUM(CASE WHEN authors IS NULL OR authors='' THEN 1 ELSE 0 END) AS missing_authors,
            SUM(CASE WHEN abstract IS NULL OR abstract='' THEN 1 ELSE 0 END) AS missing_abstract,
            SUM(CASE WHEN date IS NULL OR date='' THEN 1 ELSE 0 END) AS missing_date,
            SUM(CASE WHEN published_doi IS NOT NULL AND published_doi != '' THEN 1 ELSE 0 END) AS has_published
        FROM preprints
    """).fetchone()
    total = max(r["total"], 1)
    rows = [
        ("total records",       r["total"]),
        ("missing DOI",         r["missing_doi"]),
        ("missing title",       r["missing_title"]),
        ("missing authors",     r["missing_authors"]),
        ("missing abstract",    r["missing_abstract"]),
        ("missing date",        r["missing_date"]),
        ("has published_doi",   r["has_published"]),
    ]
    for label, n in rows:
        pct = f"({100.0*n/total:.1f}%)" if r["total"] else ""
        print(f"  {label:25s}  {n:>10,d}  {pct}")

    # --------------------------------------------------------------
    # 4. DOI prefix distribution
    # --------------------------------------------------------------
    section("4. DOI prefix distribution (sanity check on registrant)")
    cur = conn.execute("""
        SELECT
            SUBSTR(doi, 1, INSTR(doi, '/')) AS prefix,
            server,
            COUNT(*) AS n
        FROM preprints
        WHERE doi IS NOT NULL AND doi != ''
        GROUP BY prefix, server
        ORDER BY n DESC
    """)
    print(f"  {'prefix':16s}  {'server':10s}  {'count':>12s}")
    for r in cur:
        print(f"  {r['prefix']:16s}  {r['server']:10s}  {r['n']:>12,d}")
    print()
    print("  Expected:")
    print("    10.1101/   ← bioRxiv (always), medRxiv (pre-2025)")
    print("    10.64898/  ← medRxiv (post-2025 transition)")

    # --------------------------------------------------------------
    # 5. Year-by-year counts
    # --------------------------------------------------------------
    section("5. Records by posting year")
    cur = conn.execute("""
        SELECT SUBSTR(date, 1, 4) AS yr, server, COUNT(*) AS n
        FROM preprints
        WHERE date IS NOT NULL AND date != '' AND SUBSTR(date,1,4) >= '2010'
        GROUP BY yr, server
        ORDER BY yr, server
    """)
    print(f"  {'year':6s}  {'server':10s}  {'count':>10s}")
    for r in cur:
        print(f"  {r['yr']:6s}  {r['server']:10s}  {r['n']:>10,d}")

    # --------------------------------------------------------------
    # 6. 5 most recent records (eyeball test)
    # --------------------------------------------------------------
    section("6. 5 most recent records (manual eyeball)")
    cur = conn.execute("""
        SELECT doi, server, date, title, authors, published_doi
        FROM preprints
        WHERE date IS NOT NULL AND date != ''
        ORDER BY date DESC, doi DESC
        LIMIT 5
    """)
    for r in cur:
        pub = f"  → published as {r['published_doi']}" if r["published_doi"] else ""
        print(f"  [{r['date']}] {r['server']}  {r['doi']}{pub}")
        print(f"      {(r['title'] or '')[:90]}")
        print(f"      authors: {(r['authors'] or '')[:90]}")
        print()

    # --------------------------------------------------------------
    # 7. FTS5 consistency
    # --------------------------------------------------------------
    section("7. FTS5 index consistency")
    main_n = conn.execute("SELECT COUNT(*) FROM preprints").fetchone()[0]
    fts_n = conn.execute("SELECT COUNT(*) FROM preprints_fts").fetchone()[0]
    print(f"  preprints table:    {main_n:>12,d}")
    print(f"  preprints_fts:      {fts_n:>12,d}")
    if main_n == fts_n:
        print(f"  ✓ counts match")
    else:
        diff = abs(main_n - fts_n)
        print(f"  ⚠ differ by {diff:,d} "
              f"({'main has more' if main_n > fts_n else 'FTS has more'})")
        print(f"    Some FTS rows may be in-flight if the downloader is running.")

    # --------------------------------------------------------------
    # 8. Sample FTS search — proves search actually works
    # --------------------------------------------------------------
    surname_norm = args.sample_author.lower()
    # Strip apostrophes/hyphens to match the index normalization
    for ch in "'-":
        surname_norm = surname_norm.replace(ch, "")

    section(f"8. Sample FTS author search: authors contains '{surname_norm}'")
    try:
        cur = conn.execute("""
            SELECT p.doi, p.server, p.date, p.title, p.authors, p.published_doi
            FROM preprints_fts
            JOIN preprints p ON p.doi = preprints_fts.doi
            WHERE preprints_fts MATCH ?
            LIMIT 5
        """, (f'authors:{surname_norm}',))
        rows = cur.fetchall()
        if not rows:
            print(f"  No hits for surname '{surname_norm}'.")
            print(f"  Try a more common surname:  --sample-author Smith")
        else:
            print(f"  Found {len(rows)} sample hits:")
            for r in rows:
                pub = f" → {r['published_doi']}" if r["published_doi"] else ""
                print(f"  [{r['date']}] {r['server']}  {r['doi']}{pub}")
                print(f"      {(r['title'] or '')[:80]}")
                print(f"      {(r['authors'] or '')[:80]}")
    except sqlite3.OperationalError as e:
        print(f"  FTS query failed: {e}")
        print(f"  This likely means FTS5 isn't enabled in your SQLite build.")

    # --------------------------------------------------------------
    # 9. Checkpoint state
    # --------------------------------------------------------------
    section("9. Download checkpoint state")
    try:
        cur = conn.execute("""
            SELECT server, from_date, to_date, cursor, completed, updated_at
            FROM download_checkpoints
            ORDER BY server, from_date
        """)
        rows = cur.fetchall()
        if not rows:
            print("  (no checkpoint rows yet)")
        else:
            print(f"  {'server':10s}  {'from':12s}  {'to':12s}  "
                  f"{'cursor':>10s}  done?  updated_at")
            for r in rows:
                done = "✓" if r["completed"] else "…"
                print(f"  {r['server']:10s}  {r['from_date']:12s}  "
                      f"{r['to_date']:12s}  {r['cursor']:>10,d}  "
                      f"{done:5s}  {r['updated_at']}")
    except sqlite3.OperationalError as e:
        print(f"  checkpoint table issue: {e}")

    # --------------------------------------------------------------
    # 10. Sanity flags
    # --------------------------------------------------------------
    section("10. Sanity flags")
    flags = []

    # Duplicate DOIs (shouldn't happen due to PRIMARY KEY, but check)
    cur = conn.execute("""
        SELECT doi, COUNT(*) AS n FROM preprints GROUP BY doi HAVING n > 1 LIMIT 5
    """)
    dups = cur.fetchall()
    if dups:
        flags.append(f"⚠ {len(dups)} duplicate DOIs found (sample): "
                     + ", ".join(d['doi'] for d in dups))

    # Empty DOI
    empty_doi = conn.execute(
        "SELECT COUNT(*) FROM preprints WHERE doi IS NULL OR doi = ''"
    ).fetchone()[0]
    if empty_doi > 0:
        flags.append(f"⚠ {empty_doi:,d} records with empty DOI")

    # DOIs that don't start with 10.1101 or 10.64898
    weird = conn.execute("""
        SELECT COUNT(*) FROM preprints
        WHERE doi NOT LIKE '10.1101/%' AND doi NOT LIKE '10.64898/%'
    """).fetchone()[0]
    if weird > 0:
        flags.append(f"⚠ {weird:,d} records with unexpected DOI prefix")

    # Future-dated records (shouldn't happen)
    cur = conn.execute("SELECT COUNT(*) FROM preprints WHERE date > date('now')")
    future = cur.fetchone()[0]
    if future > 0:
        flags.append(f"⚠ {future:,d} records dated in the future (clock issue?)")

    # Very old records (older than 2013-11 — bioRxiv launch)
    cur = conn.execute(
        "SELECT COUNT(*) FROM preprints WHERE date != '' AND date < '2013-11-01'"
    )
    old = cur.fetchone()[0]
    if old > 0:
        flags.append(f"⚠ {old:,d} records dated before bioRxiv existed "
                     "(2013-11-01) — data quality issue?")

    if not flags:
        print("  ✓ no sanity issues found")
    else:
        for f in flags:
            print(f"  {f}")

    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
