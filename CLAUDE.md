# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`biorxiv_finder` takes local PubMed XML files (PMC-style records) and finds the
corresponding bioRxiv/medRxiv preprint for each article. It runs offline-friendly
(stdlib `urllib`; `requests` is optional and never required) and queries several
public APIs.

## Commands

```bash
# Run the pipeline (run.py is a thin wrapper for `python -m biorxiv_finder.cli`)
python run.py <input.xml | input.xml.gz | directory/>
python run.py data/ --out results.jsonl --summary summary.csv --workers 4 --rate 5

# Common flags: --resume / --rerun-misses, --journal-preset cns|nature|cell|science,
# --no-title-match (skip Step 4), --no-pmc-fulltext (skip Step 5),
# --biorxiv-db ../biorxiv.db (enable Step 6), --no-embedding, --limit N

# Optional ML deps for SPECTER2 abstract-embedding scoring (Steps 4 & 6).
# Without them the pipeline still runs (title-only scoring) — see --no-embedding.
pip install -r requirements.txt

# Tests — plain scripts, no pytest. Run individually:
python tests/test_pipeline.py
python tests/test_step4.py
# Run all (test_end_to_end.py needs network):
for t in tests/test_*.py; do python "$t" || break; done

# Build / inspect the local SQLite index used by Step 6
python tools/build_biorxiv_index.py --db ../biorxiv.db --from 2020-01-01 --to 2026-05-31
python tools/check_index.py --db ../biorxiv.db
python tools/check_integrity.py --db ../biorxiv.db

# Embed the local index for Step 6 semantic matching (GPU; run after build).
# Idempotent — only preprints missing an embedding are processed.
python tools/embed_index.py --db ../biorxiv.db        # or: sbatch embed_index.slurm

# Diagnose Step 4 misses / tune embedding thresholds (need a results.jsonl)
python tools/diagnose_step4.py results.jsonl
python tools/calibrate_thresholds.py results.jsonl

# Evaluate Step 6 fuzzy-layer recall/precision against ground truth
# (PreprintToPaper dataset, Zenodo 17992421). GPU; see eval.slurm.
python tools/eval_with_preprinttopaper.py preprint_to_paper_dataset.csv --db ../biorxiv.db
```

## Architecture

The pipeline is a **short-circuit cascade**: `pipeline.find_biorxiv_for_article`
runs Steps 1→6 in order and returns on the first hit. Steps are ordered cheap→
expensive and structured→fuzzy:

1. **Step 1** (`step1_biorxiv_pubs`) — bioRxiv `/pubs/{server}/{doi}` endpoint; structured, highest precision.
2. **Step 2** (`step2_crossref`) — CrossRef `relation.has-preprint`.
3. **Step 3** (`step3_europepmc`) — Europe PMC `commentCorrectionList`.
4. **Step 4** (`step4_title_match`) — Europe PMC fuzzy title+author search; most expensive API step. **Auto-skipped when `--biorxiv-db` is given** (Step 6 supersedes it) unless `--keep-step4`; disable always with `--no-title-match`.
5. **Step 5** (`step5_pmc_fulltext`) — scans PMC full text for author-declared preprint refs; only runs when the article has a PMCID; disable with `--no-pmc-fulltext`.
6. **Step 6** (`step6_local_index`) — local bioRxiv/medRxiv index search; only runs when `--biorxiv-db` is given. The primary fuzzy matcher. Candidate **generation** unions three sources (semantic top-K over the whole embedded corpus, author FTS, title-token FTS); candidate **judgement** is `scoring.decide_match` + hard rules. See below.

Steps 1–3 yield `confidence=high`; Steps 4–6 yield `medium` unless reverse-validated (or Step 6's H1 hard rule fired → `high`).

### Step 6 candidate generation (`index_vectors.py`)

Step 6 separates recall (generation) from precision (judgement), à la PreprintMatch:

- **Semantic top-K** (`index_vectors.py`): all ~413k preprint embeddings are loaded once into a ~1.3 GB in-memory numpy matrix (process-wide singleton, lock-guarded). For each article the top-`--semantic-topk` (default 200) nearest preprints by cosine are retrieved over the *entire* corpus — no author/title filter. This is the recall engine: it works even when the author list changed completely between preprint and publication.
- Plus author-surname FTS and 2-token title FTS. All three sources are UNIONed, deduped, capped at `MAX_CANDIDATES`.
- Disable semantic retrieval with `--semantic-topk 0` (leaves FTS only).

### Semantic matching (Steps 4 & 6)

Candidate acceptance in Steps 4 & 6 is **not** three hard `AND` gates. It runs
through `scoring.decide_match`, a *compensatory* rule that combines lexical
title similarity with SPECTER2 abstract-embedding cosine similarity:

- `embedding.py` wraps SPECTER2 (`allenai/specter2_base` + the `allenai/specter2`
  proximity adapter when the HF `adapters` library is present; otherwise the
  base model alone). Deps are lazy — if torch/transformers are missing,
  `is_available()` is False and steps fall back to title-only scoring. NB:
  `is_available()` deliberately does **not** import `adapters`, because an
  unrelated local package of that name can shadow the HF library.
- The pipeline encodes the article's `title+abstract` **once** (lazily, only if
  Steps 1–3 miss) and passes the vector to both Step 4 and Step 6.
- `decide_match` accept paths: H1 hard rule (verbatim abstract opening) or a
  near-identical abstract (cosine ≥ 0.97) accept even without author overlap;
  `title_sim ≥ 0.75` or H2 (exact pre-colon title) accept with authors; a
  strong abstract (≥ 0.95, corroborated by title or ≥4 author overlap) rescues
  a weak title. Hard rules H1/H2 are `scoring.abstract_prefix_match` /
  `title_colon_match`. Thresholds live in `scoring.Thresholds`.
- Step 6 reads precomputed preprint vectors from the `embedding` BLOB column
  of the index (filled by `tools/embed_index.py`). Step 4 encodes EuropePMC
  candidate abstracts on the fly (cached per DOI; search uses `resultType=core`
  to obtain `abstractText`).

### Cross-cutting concerns

- **bioRxiv vs medRxiv** (`server_detection.py`): both share DOI prefix `10.1101/`
  (medRxiv also uses `10.64898/` post-2025), so the DOI string alone can't tell them
  apart. The home server is resolved by querying `/details/{server}/{doi}` and
  **trusting the `server` field inside the returned record**, not the URL queried —
  the bioRxiv API serves both corpora and returns cross-server records. Use
  `fetch_details_any_server` (authoritative; answers server + metadata in one pass).
- **HTTP** (`http_utils.py`): a single process-global token-bucket throttle
  (`configure_rate`, `--rate`) governs *all* requests, even across `--workers`
  threads, so parallelism stays polite. Retries 429/5xx with exponential backoff;
  treats 404 as "not found" rather than an error.
- **Cache** (`cache.py`): file-per-key JSON cache under `.biorxiv_cache/`. Keys are
  prefixed with `CACHE_SCHEMA_VERSION` — **bump it whenever a bug fix would make
  previously-cached values wrong**; old entries are then ignored without users
  needing to clear the dir. The pipeline also caches whole `MatchResult`s under a
  `match:vN:{pmid}` key (currently `v10`) — bump that prefix in `pipeline.py`
  separately when step logic changes. Step 4's EuropePMC search has its own
  versioned key (`step4_search:v4`), as do per-DOI candidate embeddings
  (`step4_emb:v1`).

### Data flow

`parse_pubmed_xml.iter_articles` (Step 0) parses `.xml`/`.xml.gz` into
`ArticleMeta` dataclasses → `article_filter` drops articles by journal/DOI rules
(`--journal-preset`, `--journal-prefix`, `--journal-substring`, `--require-doi`)
→ pipeline → `MatchResult`. `cli.py` streams results to JSONL (full detail per
PMID, including each step's `details`) and CSV (flat summary). All models are in
`models.py`.

### Resume semantics

`--resume` skips PMIDs already in `--out`. `--rerun-misses` (with `--resume`)
**rewrites the JSONL in place**, keeping only `found=true` rows and re-processing
prior misses — used after a bug fix that may have caused false negatives. The CSV
is append-only and not deduplicated.
