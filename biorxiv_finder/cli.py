"""Command-line entry point.

Usage:
    python -m biorxiv_finder.cli <input_path> [options]

<input_path> can be a single .xml / .xml.gz, or a directory (recursive).
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

from .cache import FileCache
from .http_utils import configure_rate
from .models import ArticleMeta, MatchResult
from .parse_pubmed_xml import iter_articles, iter_xml_files
from .pipeline import find_biorxiv_for_article
from .article_filter import filter_from_args, PRESETS


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # Quieten urllib3 etc.
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def write_jsonl_line(fh, obj: dict) -> None:
    fh.write(json.dumps(obj, ensure_ascii=False, default=str))
    fh.write("\n")
    fh.flush()


def write_summary_header(fh) -> csv.writer:
    w = csv.writer(fh)
    w.writerow([
        "pmid",
        "input_doi",
        "found",
        "matched_via",
        "biorxiv_doi",
        "server",
        "confidence",
        "elapsed_sec",
        "n_errors",
        "title",
    ])
    return w


def append_summary(w: csv.writer, r: MatchResult, fh=None) -> None:
    w.writerow([
        r.pmid,
        r.input_doi or "",
        "1" if r.found else "0",
        r.matched_via or "",
        r.biorxiv_doi or "",
        r.server or "",
        r.confidence,
        f"{r.elapsed_sec:.3f}",
        len(r.errors),
        (r.input_title or "")[:200],
    ])
    if fh is not None:
        fh.flush()


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="biorxiv_finder",
        description="Find bioRxiv/medRxiv preprints for PubMed XML records.",
    )
    p.add_argument("input", help="Path to .xml / .xml.gz / directory")
    p.add_argument("--out", default="results.jsonl",
                   help="Output JSONL file (default: results.jsonl)")
    p.add_argument("--summary", default="summary.csv",
                   help="Summary CSV file (default: summary.csv)")
    p.add_argument("--cache-dir", default=".biorxiv_cache",
                   help="Cache directory (default: .biorxiv_cache)")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel workers (default: 1, sequential)")
    p.add_argument("--rate", type=float, default=5.0,
                   help="Global HTTP rate cap, req/sec (default: 5)")
    p.add_argument("--limit", type=int, default=0,
                   help="Process at most N articles (0 = no limit)")
    p.add_argument("--resume", action="store_true",
                   help="Skip PMIDs already present in --out")
    p.add_argument("--rerun-misses", action="store_true",
                   help="With --resume, re-process PMIDs that were previously "
                        "found=false (useful after a bug fix that may have "
                        "caused false misses). Found hits are still skipped.")
    p.add_argument("--journal-preset", default=None,
                   help="Only process articles from a preset journal family: "
                        "'cns' (Cell+Nature+Science+sisters), 'nature', "
                        "'cell', or 'science'. Drastically boosts hit rate.")
    p.add_argument("--journal-prefix", action="append", default=[],
                   help="Additional DOI prefix to keep (repeatable). "
                        "E.g. --journal-prefix 10.1371/journal.pbio. "
                        "Combined with --journal-preset if both given.")
    p.add_argument("--journal-substring", action="append", default=[],
                   help="Additional journal-name substring to keep (CI, "
                        "repeatable). E.g. --journal-substring eLife")
    p.add_argument("--require-doi", action="store_true",
                   help="Skip articles without a DOI (Step 1/2 can't run "
                        "without one anyway).")
    p.add_argument("--keep-all-pub-types", action="store_true",
                   help="Do NOT drop reviews / editorials / corrections / "
                        "retractions by PubMed PublicationType. By default "
                        "these are excluded — they aren't primary research "
                        "and their generic abstracts cause false matches.")
    p.add_argument("--no-title-match", action="store_true",
                   help="Disable Step 4 (title+author fuzzy matching). "
                        "Step 4 is the most expensive step but catches "
                        "preprints with no metadata link.")
    p.add_argument("--keep-step4", action="store_true",
                   help="Keep running Step 4 (EuropePMC search) even when "
                        "--biorxiv-db is given. By default Step 4 is skipped "
                        "in that case — Step 6's local semantic search covers "
                        "the same ground with full coverage and no API calls.")
    p.add_argument("--no-pmc-fulltext", action="store_true",
                   help="Disable Step 5 (PMC full text scan for "
                        "author-declared preprint references). Requires "
                        "PMCID; skipped automatically for non-PMC papers.")
    p.add_argument("--biorxiv-db", default=None,
                   help="Path to a local bioRxiv SQLite index built by "
                        "tools/build_biorxiv_index.py. If provided, Step 6 "
                        "(local-index search) runs as a final fallback. "
                        "This is the 'direct bioRxiv search' that has "
                        "100%% coverage of bioRxiv/medRxiv.")
    p.add_argument("--no-embedding", action="store_true",
                   help="Disable SPECTER2 abstract-embedding similarity in "
                        "Steps 4 & 6 (fall back to title-only scoring). "
                        "Embeddings are used automatically when the ML deps "
                        "in requirements.txt are installed.")
    p.add_argument("--semantic-topk", type=int, default=200,
                   help="Step 6: number of nearest preprints retrieved per "
                        "article by global semantic search over the embedded "
                        "index (default: 200; 0 disables semantic retrieval, "
                        "leaving only author/title FTS).")
    p.add_argument("--matcher-mode", choices=["rules", "A", "B", "AB"],
                   default="rules",
                   help="Step 6 matcher: 'rules' (decide_match, default), "
                        "'A' (cross-encoder rerank), 'B' (fine-tuned "
                        "bi-encoder), 'AB' (both). A/AB need models/"
                        "cross_encoder; B/AB need models/biencoder_ft and the "
                        "embedding_ft index column.")
    p.add_argument("--no-published-doi-check", action="store_true",
                   help="Disable the published_doi rejection — by default "
                        "Step 4 and Step 6 reject candidate preprints whose "
                        "preprint→published link points to a *different* "
                        "journal article (catches the ARF3-class false "
                        "positive). Use only as an emergency escape.")
    p.add_argument("--progress-every", type=int, default=50,
                   help="Log a progress summary every N articles (default: 50)")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-article INFO lines (still shows progress summary)")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args(argv)

    setup_logging(args.verbose)
    configure_rate(args.rate)

    out_path = Path(args.out)
    summary_path = Path(args.summary)
    cache = FileCache(args.cache_dir)

    # Resume: read existing PMIDs from out file.
    # If --rerun-misses, only skip PMIDs that were previously FOUND.
    # The misses get re-processed (useful after a bug fix).
    skip_pmids: set[str] = set()
    rerun_count = 0
    if args.resume and out_path.exists():
        # In rerun_misses mode, we'll rewrite the jsonl in place keeping
        # only the FOUND rows. Otherwise we just collect all PMIDs to skip.
        if args.rerun_misses:
            kept_lines: List[str] = []
            with out_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        o = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    pid = o.get("pmid")
                    if not pid:
                        continue
                    pid = str(pid)
                    if o.get("found"):
                        skip_pmids.add(pid)
                        kept_lines.append(line if line.endswith("\n") else line + "\n")
                    else:
                        rerun_count += 1
            # Rewrite the jsonl with only found rows so we can append cleanly.
            tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                f.writelines(kept_lines)
            tmp_path.replace(out_path)
            # Same for the CSV: we don't try to filter it (it's append-only and
            # downstream tools can dedup by max(elapsed_sec) or last-write-wins).
            # If you want a clean CSV, just delete it and let it regenerate.
            logging.info(
                "Resuming with --rerun-misses: kept %d found rows in %s, "
                "will re-process %d previously-missed PMIDs",
                len(skip_pmids), out_path, rerun_count,
            )
        else:
            with out_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        o = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    pid = o.get("pmid")
                    if pid:
                        skip_pmids.add(str(pid))
            logging.info("Resuming: %d PMIDs already in %s (will skip)",
                         len(skip_pmids), out_path)

    # Build article filter
    try:
        article_filter = filter_from_args(
            preset=args.journal_preset,
            extra_doi_prefixes=args.journal_prefix or None,
            extra_journal_substrings=args.journal_substring or None,
            require_doi=args.require_doi,
            exclude_pub_types=() if args.keep_all_pub_types else None,
        )
    except ValueError as e:
        logging.error("Filter config error: %s", e)
        return 2

    if (article_filter.has_rules or article_filter.require_doi
            or article_filter._exclude_pub_types_lc):
        parts = []
        if args.journal_preset:
            preset_info = PRESETS[args.journal_preset]
            parts.append(f"preset={args.journal_preset} ({preset_info['description']})")
        if args.journal_prefix:
            parts.append(f"extra DOI prefixes: {args.journal_prefix}")
        if args.journal_substring:
            parts.append(f"journal substrings: {args.journal_substring}")
        if args.require_doi:
            parts.append("requiring DOI")
        if article_filter._exclude_pub_types_lc:
            parts.append(f"excluding {len(article_filter._exclude_pub_types_lc)} "
                         "non-research pub types (review/editorial/correction/…)")
        logging.info("Article filter active: %s", "; ".join(parts))

    # Open output files
    out_mode = "a" if args.resume else "w"
    summary_mode = "a" if args.resume and summary_path.exists() else "w"

    out_fh = out_path.open(out_mode, encoding="utf-8")
    summary_fh = summary_path.open(summary_mode, encoding="utf-8", newline="")
    if summary_mode == "w":
        sum_w = write_summary_header(summary_fh)
    else:
        sum_w = csv.writer(summary_fh)

    # Count files for the progress message
    files = list(iter_xml_files(args.input))
    total_bytes = 0
    for f in files:
        try:
            total_bytes += f.stat().st_size
        except OSError:
            pass
    logging.info("Found %d XML file(s) under %s (total %.1f MB)",
                 len(files), args.input, total_bytes / 1024 / 1024)
    logging.info(
        "Starting pipeline (rate=%.1f req/s, workers=%d, cache=%s).",
        args.rate, args.workers, args.cache_dir,
    )
    logging.info(
        "Each article makes 1-3 HTTP requests for Steps 1-3, plus 1-50 "
        "candidate lookups for Step 4 and one PMC fetch for Step 5 (only "
        "when previous steps miss). A PubMed baseline file (~30k articles) "
        "typically takes 1-3 hours."
    )

    # Build the iterator of articles
    filter_stats = {"considered": 0, "passed_filter": 0, "skipped_done": 0}

    def article_stream():
        n = 0
        for art in iter_articles(args.input):
            filter_stats["considered"] += 1
            if art.pmid in skip_pmids:
                filter_stats["skipped_done"] += 1
                continue
            if not article_filter.matches(art):
                continue
            filter_stats["passed_filter"] += 1
            if args.limit and n >= args.limit:
                return
            n += 1
            yield art

    stats = {
        "total": 0,
        "found": 0,
        "by_step": {"biorxiv_pubs": 0, "crossref": 0, "europepmc": 0,
                    "title_match": 0, "pmc_fulltext": 0, "local_index": 0},
        "errors": 0,
    }
    t_start = time.time()

    # Step 4 (EuropePMC search) is redundant once a local index is supplied:
    # Step 6's global semantic search covers the full bioRxiv/medRxiv corpus
    # with no API calls. Skip Step 4 by default in that case.
    enable_step4 = not args.no_title_match
    if args.biorxiv_db and not args.keep_step4:
        enable_step4 = False
        logging.info("Step 4 (EuropePMC search) auto-skipped: Step 6 local "
                     "semantic search supersedes it (--keep-step4 to keep).")
    elif args.biorxiv_db and enable_step4:
        logging.info("Step 4 (EuropePMC search) kept on (--keep-step4).")

    def process_one(art: ArticleMeta) -> MatchResult:
        try:
            return find_biorxiv_for_article(
                art, cache=cache,
                enable_title_match=enable_step4,
                enable_pmc_fulltext=not args.no_pmc_fulltext,
                local_index_db=args.biorxiv_db,
                enable_embedding=not args.no_embedding,
                semantic_topk=args.semantic_topk,
                matcher_mode=args.matcher_mode,
                check_published_doi=not args.no_published_doi_check,
            )
        except Exception as e:
            logging.exception("Unhandled error for PMID %s: %s", art.pmid, e)
            r = MatchResult(
                pmid=art.pmid,
                input_doi=art.doi,
                input_title=art.title,
            )
            r.errors.append(f"fatal: {e}")
            return r

    try:
        if args.workers <= 1:
            # Sequential
            for art in article_stream():
                r = process_one(art)
                _handle(r, out_fh, sum_w, stats,
                        quiet=args.quiet,
                        progress_every=args.progress_every,
                        t_start=t_start,
                        summary_fh=summary_fh)
        else:
            # Parallel; throttle is still process-global so it stays polite
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {}
                # Drip-feed futures so memory stays bounded
                stream_it = article_stream()
                while True:
                    # Keep the queue topped up
                    while len(futs) < args.workers * 2:
                        try:
                            art = next(stream_it)
                        except StopIteration:
                            break
                        futs[ex.submit(process_one, art)] = art.pmid
                    if not futs:
                        break
                    done_futs = []
                    for fut in as_completed(list(futs.keys()), timeout=None):
                        done_futs.append(fut)
                        break  # process one at a time so we keep streaming
                    for fut in done_futs:
                        futs.pop(fut, None)
                        try:
                            r = fut.result()
                        except Exception as e:
                            logging.exception("Worker raised: %s", e)
                            continue
                        _handle(r, out_fh, sum_w, stats,
                                quiet=args.quiet,
                                progress_every=args.progress_every,
                                t_start=t_start,
                                summary_fh=summary_fh)
    finally:
        out_fh.close()
        summary_fh.close()

    elapsed = time.time() - t_start
    rate_str = (f"{stats['found']}/{stats['total']}={100.0*stats['found']/stats['total']:.1f}%"
                if stats["total"] else "0/0")
    logging.info(
        "Done. processed=%d, found=%d (%s) — biorxiv_pubs=%d, crossref=%d, "
        "europepmc=%d, title_match=%d, pmc_fulltext=%d, local_index=%d, "
        "errors=%d, elapsed=%.1fs",
        stats["total"], stats["found"], rate_str,
        stats["by_step"]["biorxiv_pubs"],
        stats["by_step"]["crossref"],
        stats["by_step"]["europepmc"],
        stats["by_step"]["title_match"],
        stats["by_step"]["pmc_fulltext"],
        stats["by_step"]["local_index"],
        stats["errors"], elapsed,
    )
    if article_filter.has_rules or article_filter.require_doi or skip_pmids:
        logging.info(
            "Filter stats: considered=%d, passed_filter=%d, skipped_done=%d",
            filter_stats["considered"],
            filter_stats["passed_filter"],
            filter_stats["skipped_done"],
        )

    return 0


def _format_duration(seconds: float) -> str:
    """Format seconds as '1h23m' or '45s'."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    h = seconds // 3600
    m = (seconds % 3600) // 60
    return f"{h}h{m:02d}m"


def _handle(
    r: MatchResult,
    out_fh,
    sum_w: csv.writer,
    stats: dict,
    quiet: bool = False,
    progress_every: int = 50,
    t_start: float = 0.0,
    summary_fh=None,
) -> None:
    stats["total"] += 1
    if r.found:
        stats["found"] += 1
        if r.matched_via in stats["by_step"]:
            stats["by_step"][r.matched_via] += 1
    if r.errors:
        stats["errors"] += 1
    write_jsonl_line(out_fh, r.to_dict())
    append_summary(sum_w, r, fh=summary_fh)

    # Per-article line (concise)
    if not quiet:
        status = "FOUND" if r.found else "miss "
        via = r.matched_via or "-"
        srv = r.server or "-"
        bdoi = r.biorxiv_doi or "-"
        logging.info(
            "[%6d] pmid=%s %s via=%-12s server=%-7s biorxiv_doi=%s  (%.1fs)",
            stats["total"], r.pmid, status, via, srv, bdoi, r.elapsed_sec,
        )

    # Progress summary every N
    if progress_every > 0 and stats["total"] % progress_every == 0:
        elapsed = time.time() - t_start
        rate = stats["total"] / elapsed if elapsed > 0 else 0.0
        # We don't know the grand total when streaming a huge file,
        # but we can still show throughput.
        logging.info(
            "--- progress: %d processed, %d found (%.1f%%), %.2f articles/s, elapsed=%s ---",
            stats["total"], stats["found"],
            100.0 * stats["found"] / stats["total"] if stats["total"] else 0.0,
            rate, _format_duration(elapsed),
        )


if __name__ == "__main__":
    raise SystemExit(main())
