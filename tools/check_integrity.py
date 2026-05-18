"""Verify integrity and redundancy of a local bioRxiv/medRxiv SQLite index.

Checks performed:
  Completeness:
    1. Record counts by server
    2. Required-field null/empty rates (title, authors, date, ...)
    3. Date range coverage (gaps, latest posting date)
    4. DOI format validity (10.1101/* vs 10.64898/* vs other)
    5. FTS5 index row count vs main table

  Redundancy:
    6. DOI duplicate detection in main table (should be 0 — DOI is PK)
    7. FTS5 duplicate detection
    8. FTS5 orphans (FTS rows with no matching preprint row)
    9. Missing FTS entries (preprint rows with no FTS row)
   10. Version count per DOI (how many records have multiple versions)

  Smoke test:
   11. Run a known-good FTS query

Usage:
    python tools/verify_biorxiv_index.py --db /path/to/biorxiv.db
"""
from __future__ import annotations
import argparse
import sqlite3
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", required=True, help="Path to biorxiv.db")
    args = p.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"DB not found: {db_path}", file=sys.stderr)
        return 2

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    def H(s):
        print()
        print("=" * 64)
        print(s)
        print("=" * 64)

    def fmt_n(n):
        return f"{n:>10,d}"

    # --- 1. Counts by server -------------------------------------------
    H("1. RECORD COUNTS")
    cur.execute("SELECT server, COUNT(*) FROM preprints GROUP BY server ORDER BY server")
    rows = cur.fetchall()
    for srv, n in rows:
        print(f"  {srv:10s}  {fmt_n(n)}")
    cur.execute("SELECT COUNT(*) FROM preprints")
    total = cur.fetchone()[0]
    print(f"  {'TOTAL':10s}  {fmt_n(total)}")

    # bioRxiv reported ~262k unique preprints for 2020-01-01..2026-05-12
    # (count_new_papers). If your range matches, you should see roughly that.
    by_server = dict(rows)
    biorxiv_n = by_server.get("biorxiv", 0)
    medrxiv_n = by_server.get("medrxiv", 0)
    if biorxiv_n:
        if biorxiv_n < 200_000:
            print(f"  ⚠ bioRxiv count seems low — expected ~260k for full range")
        elif biorxiv_n > 280_000:
            print(f"  ⚠ bioRxiv count seems high — expected ~260k unique preprints")
        else:
            print(f"  ✓ bioRxiv count in expected range (~260k)")

    # --- 2. Field completeness ----------------------------------------
    H("2. FIELD COMPLETENESS (NULL or empty)")
    if total == 0:
        print("  (DB empty — nothing to check)")
        return 1

    for field, required in [
        ("title", True), ("authors", True), ("date", True),
        ("server", True), ("abstract", False), ("category", False),
        ("version", False),
    ]:
        if field == "version":
            cur.execute(f"SELECT COUNT(*) FROM preprints WHERE {field} IS NULL")
        else:
            cur.execute(
                f"SELECT COUNT(*) FROM preprints "
                f"WHERE {field} IS NULL OR {field} = ''"
            )
        miss = cur.fetchone()[0]
        pct = 100.0 * miss / total
        if required:
            marker = "✓" if miss == 0 else ("⚠" if pct < 1 else "✗")
        else:
            marker = " "
        req_tag = "(required)" if required else "(optional)"
        print(f"  {marker} {field:10s} {req_tag:11s}  missing: {fmt_n(miss)}  ({pct:>5.2f}%)")

    # --- 3. Date range ------------------------------------------------
    H("3. DATE RANGE")
    cur.execute(
        "SELECT MIN(date), MAX(date) FROM preprints WHERE date != ''"
    )
    earliest, latest = cur.fetchone()
    print(f"  Earliest:  {earliest}")
    print(f"  Latest:    {latest}")

    # Year breakdown (bar chart)
    cur.execute("""
        SELECT substr(date, 1, 4) AS yr, COUNT(*) AS n
        FROM preprints WHERE date != ''
        GROUP BY yr ORDER BY yr
    """)
    rows = cur.fetchall()
    if rows:
        max_n = max(n for _, n in rows)
        scale = 40.0 / max_n
        print(f"  By year:")
        for yr, n in rows:
            bar = "█" * max(1, int(n * scale))
            print(f"    {yr}  {n:>7,d}  {bar}")

    # --- 4. DOI format validity ---------------------------------------
    H("4. DOI FORMAT")
    cur.execute("SELECT COUNT(*) FROM preprints WHERE doi LIKE '10.1101/%'")
    n_1101 = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM preprints WHERE doi LIKE '10.64898/%'")
    n_64898 = cur.fetchone()[0]
    cur.execute(
        "SELECT COUNT(*) FROM preprints "
        "WHERE doi NOT LIKE '10.1101/%' AND doi NOT LIKE '10.64898/%'"
    )
    n_other = cur.fetchone()[0]
    print(f"  10.1101/*  (bioRxiv):       {fmt_n(n_1101)}")
    print(f"  10.64898/* (medRxiv new):   {fmt_n(n_64898)}")
    print(f"  Other:                       {fmt_n(n_other)}")
    if n_other > 0:
        cur.execute(
            "SELECT doi FROM preprints "
            "WHERE doi NOT LIKE '10.1101/%' AND doi NOT LIKE '10.64898/%' "
            "LIMIT 5"
        )
        print(f"  Sample 'other' DOIs:")
        for (doi,) in cur.fetchall():
            print(f"    {doi}")

    # --- 5. FTS index size --------------------------------------------
    H("5. FTS5 INDEX SIZE")
    cur.execute("SELECT COUNT(*) FROM preprints_fts")
    fts_n = cur.fetchone()[0]
    print(f"  preprints table:   {fmt_n(total)}")
    print(f"  preprints_fts:     {fmt_n(fts_n)}")
    diff = abs(fts_n - total)
    if diff == 0:
        print("  ✓ FTS row count matches main table exactly")
    else:
        pct = 100.0 * diff / total
        marker = "⚠" if pct < 1 else "✗"
        print(f"  {marker} Mismatch: {fmt_n(diff)} difference ({pct:.2f}%)")

    # --- 6. DOI duplicates in main (should be impossible) --------------
    H("6. DOI UNIQUENESS (main table)")
    cur.execute("SELECT COUNT(DISTINCT doi) FROM preprints")
    distinct = cur.fetchone()[0]
    print(f"  Total rows:       {fmt_n(total)}")
    print(f"  Distinct DOIs:    {fmt_n(distinct)}")
    if total == distinct:
        print(f"  ✓ No duplicates (DOI is PRIMARY KEY, so this is expected)")
    else:
        print(f"  ✗ {total - distinct} duplicate DOIs — schema is broken!")

    # --- 7. FTS5 duplicates ------------------------------------------
    H("7. FTS5 DUPLICATE DETECTION")
    cur.execute("""
        SELECT doi, COUNT(*) AS n FROM preprints_fts
        GROUP BY doi HAVING n > 1 ORDER BY n DESC LIMIT 10
    """)
    dups = cur.fetchall()
    if not dups:
        print(f"  ✓ No duplicate DOIs in FTS index")
    else:
        cur.execute("""
            SELECT COUNT(*) FROM (
                SELECT doi FROM preprints_fts GROUP BY doi HAVING COUNT(*) > 1
            )
        """)
        n_dup_dois = cur.fetchone()[0]
        print(f"  ✗ Found {n_dup_dois} DOIs with multiple FTS entries.")
        print(f"  Top offenders:")
        for doi, n in dups:
            print(f"    {n}× {doi}")

    # --- 8. FTS orphans (in FTS but not in main) -----------------------
    H("8. FTS ORPHANS (FTS rows with no matching preprint)")
    cur.execute("""
        SELECT COUNT(*) FROM preprints_fts f
        WHERE NOT EXISTS (SELECT 1 FROM preprints p WHERE p.doi = f.doi)
    """)
    orphans = cur.fetchone()[0]
    if orphans == 0:
        print(f"  ✓ No orphan FTS rows")
    else:
        print(f"  ✗ {orphans} FTS rows have no matching main-table row")

    # --- 9. Missing FTS entries (in main but not in FTS) --------------
    H("9. MISSING FTS ENTRIES (preprint rows with no FTS row)")
    cur.execute("""
        SELECT COUNT(*) FROM preprints p
        WHERE NOT EXISTS (SELECT 1 FROM preprints_fts f WHERE f.doi = p.doi)
    """)
    missing = cur.fetchone()[0]
    if missing == 0:
        print(f"  ✓ Every preprint has an FTS entry")
    else:
        print(f"  ✗ {missing} preprints are missing from the FTS index!")
        print(f"  (These won't be findable via Step 6 — consider rebuilding)")
        # Show samples
        cur.execute("""
            SELECT p.doi, p.title FROM preprints p
            WHERE NOT EXISTS (SELECT 1 FROM preprints_fts f WHERE f.doi = p.doi)
            LIMIT 5
        """)
        for doi, title in cur.fetchall():
            print(f"    {doi}  {(title or '')[:60]}")

    # --- 10. Version distribution (informational, not redundancy) -----
    H("10. VERSION DISTRIBUTION")
    cur.execute("""
        SELECT version, COUNT(*) FROM preprints
        WHERE version IS NOT NULL
        GROUP BY version ORDER BY version
    """)
    rows = cur.fetchall()
    if rows:
        max_n = max(n for _, n in rows)
        scale = 30.0 / max_n
        for ver, n in rows:
            bar = "█" * max(1, int(n * scale))
            print(f"  v{ver}:  {n:>7,d}  {bar}")
    print()
    cur.execute(
        "SELECT COUNT(*) FROM preprints WHERE version > 1"
    )
    n_multi = cur.fetchone()[0]
    print(f"  Records that are NOT v1: {fmt_n(n_multi)}")
    print(f"  (This is the 'latest version per DOI' — earlier versions")
    print(f"  were overwritten via INSERT...ON CONFLICT DO UPDATE.)")

    # --- 11. Published linking (informational) -----------------------
    H("11. PUBLISHED-VERSION LINKING")
    cur.execute(
        "SELECT COUNT(*) FROM preprints "
        "WHERE published_doi IS NOT NULL AND published_doi != ''"
    )
    n_linked = cur.fetchone()[0]
    pct = 100.0 * n_linked / total
    print(f"  Linked to publication:   {fmt_n(n_linked)}  ({pct:.1f}%)")
    print(f"  Unlinked (still preprint-only): {fmt_n(total - n_linked)}")

    # --- 12. Recent activity check ----------------------------------
    H("12. RECENT POSTING ACTIVITY (last 10 unique dates)")
    cur.execute("""
        SELECT date, COUNT(*) FROM preprints
        WHERE date != ''
        GROUP BY date ORDER BY date DESC LIMIT 10
    """)
    for date, n in cur.fetchall():
        print(f"  {date}  {n:>4,d}")

    # --- 13. Smoke test: known FTS query -----------------------------
    H("13. FTS5 SMOKE TEST")
    test_queries = [
        ("authors:jumper AND title:alphafold",
         "AlphaFold paper (Jumper et al)"),
        ("authors:doudna AND authors:charpentier",
         "CRISPR Doudna+Charpentier collaboration"),
        ("title:covid AND authors:fauci",
         "COVID Fauci"),
    ]
    for q, desc in test_queries:
        try:
            cur.execute(
                "SELECT doi, title FROM preprints_fts "
                "WHERE preprints_fts MATCH ? LIMIT 2", (q,))
            rows = cur.fetchall()
            print(f"  Query: {q}")
            print(f"    ({desc})")
            if rows:
                print(f"    → {len(rows)} hit(s):")
                for doi, title in rows:
                    print(f"      {doi}  {(title or '')[:60]}")
            else:
                print(f"    → No results")
        except sqlite3.OperationalError as e:
            print(f"  Query failed: {e}")
        print()

    # --- 14. File size --------------------------------------------
    H("14. FILE SIZE")
    size_mb = db_path.stat().st_size / 1024 / 1024
    print(f"  {db_path.name}:   {size_mb:>8.1f} MB")
    # WAL files if present
    for suffix in ("-wal", "-shm"):
        wal_path = db_path.with_name(db_path.name + suffix)
        if wal_path.exists():
            wal_mb = wal_path.stat().st_size / 1024 / 1024
            print(f"  {wal_path.name}: {wal_mb:>8.1f} MB")

    # --- Summary ---------------------------------------------------
    H("SUMMARY")
    issues = []
    if biorxiv_n and biorxiv_n < 200_000:
        issues.append(f"bioRxiv count low ({biorxiv_n:,} < 200k)")
    if total != distinct:
        issues.append(f"{total - distinct} duplicate DOIs in main table")
    if fts_n != total:
        issues.append(f"FTS count mismatch ({fts_n:,} vs {total:,})")
    if orphans:
        issues.append(f"{orphans} FTS orphans")
    if missing:
        issues.append(f"{missing} preprints missing from FTS")
    if dups:
        issues.append("FTS contains duplicate DOIs")
    if n_other:
        issues.append(f"{n_other} non-bioRxiv/medRxiv DOIs")

    if not issues:
        print(f"  ✓ All integrity checks passed.")
        print(f"  ✓ {total:,} preprints indexed across "
              f"{len(by_server)} server(s).")
        print(f"  ✓ DB ready to use with --biorxiv-db.")
    else:
        print(f"  Issues found:")
        for issue in issues:
            print(f"    - {issue}")

    conn.close()
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())