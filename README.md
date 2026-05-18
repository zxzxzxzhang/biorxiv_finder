# biorxiv_finder

Given local PubMed XML files (PMC-style records), find corresponding bioRxiv/medRxiv preprints using three strategies in order:

1. **Step 1**: bioRxiv `/pubs/{server}/{published_doi}` endpoint (highest precision)
2. **Step 2**: CrossRef `relation.has-preprint` field
3. **Step 3**: Europe PMC `commentCorrectionList` (Preprints comment type)

Both **bioRxiv** and **medRxiv** are supported transparently. Each result includes a `server` field telling you which one the preprint lives on. Because the two share the same DOI prefix (`10.1101/`), we resolve ambiguous cases (Steps 2 & 3) by querying the bioRxiv `/details/{server}/{doi}` endpoint to confirm the home server.

## Quick start

```bash
# Install (only stdlib + nothing required, but for clean retries we use requests; optional)
pip install requests   # optional, used if available, else urllib

# Run on a single XML file
python run.py path/to/article.xml

# Run on a single .xml.gz
python run.py path/to/article.xml.gz

# Run on a directory (recursive, handles .xml and .xml.gz)
python run.py path/to/folder/

# With more options
python run.py path/to/folder/ \
    --out results.jsonl \
    --summary summary.csv \
    --workers 4 \
    --cache-dir .cache \
    --rate 5
```

## Output

- `results.jsonl` — one JSON object per line (full result detail per PMID)
- `summary.csv` — flat table for quick inspection
- `.cache/` — file cache of each API call

## Environment variables (optional)

- `BIORXIV_FINDER_EMAIL` — sent to CrossRef as polite-pool identifier
- `BIORXIV_FINDER_TOOL`  — tool name in User-Agent
