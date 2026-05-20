#!/bin/bash
#SBATCH --job-name=rerun_match
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=06:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/rerun_match_slurm_%j.log
#SBATCH --error=logs/rerun_match_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Fully re-run the PubMed -> bioRxiv/medRxiv match pipeline from scratch,
# this time WITH the local index (Step 6) + SPECTER2 embeddings enabled.
#
# Submit with:  sbatch rerun_match.sh
#
# What "from scratch" means here:
#   - results.jsonl / summary.csv are deleted and regenerated (no --resume).
#   - The whole-result cache (match:*) is cleared so every article is
#     re-processed through Steps 1-6 with embeddings.
#   - The raw API-response cache (crossref/europepmc/step4/...) is KEPT —
#     it is content-keyed, so reusing it yields identical results without
#     re-hammering the public APIs.

set -e

cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

# --- Environment -----------------------------------------------------
module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv

# Hugging Face model cache (shared SPECTER2 download on turbo).
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

# --- Paths -----------------------------------------------------------
INPUT="/nfs/turbo/umms-drjieliu/proj/glkb_automatic_pipeline/literalgraph/staging_area/ready_to_load/pubmed/processed/pubmed26n1371.xml.gz"
BIORXIV_DB="../biorxiv.db"

# --- Clean previous run records --------------------------------------
echo "[$(date)] Removing previous results.jsonl / summary.csv ..."
rm -f results.jsonl summary.csv

echo "[$(date)] Clearing whole-result cache (match:* entries only) ..."
n=$(grep -rl '"_key": "match:' .biorxiv_cache/ 2>/dev/null | tee /tmp/match_cache_files.$$ | wc -l)
if [ "$n" -gt 0 ]; then
    xargs -r rm -f < /tmp/match_cache_files.$$
fi
rm -f /tmp/match_cache_files.$$
echo "[$(date)] Cleared $n match-result cache files (API-response cache kept)."

# --- Run the pipeline ------------------------------------------------
# --biorxiv-db enables Step 6 (local SQLite/FTS5 + precomputed embeddings).
# No --resume  -> fresh full run over every article.
echo "[$(date)] Starting match pipeline ..."
python run.py "$INPUT" \
    --out results.jsonl \
    --summary summary.csv \
    --biorxiv-db "$BIORXIV_DB" \
    --journal-preset cns \
    --workers 4 \
    --rate 5 \
    --verbose

echo "[$(date)] Done."
