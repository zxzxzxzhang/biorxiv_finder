#!/bin/bash
#SBATCH --job-name=compare_p4
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=04:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/compare_p4_slurm_%j.log
#SBATCH --error=logs/compare_p4_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Compare the P4 classifier vs the hand-tuned rules on the REAL ~1000-article
# CNS PubMed input (no ground truth — the diff is for manual inspection).
# Runs the full pipeline twice on the same articles: once with P4 disabled
# (rules), once with P4 on. Submit with:  sbatch compare_p4.slurm

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

INPUT="/nfs/turbo/umms-drjieliu/proj/glkb_automatic_pipeline/literalgraph/staging_area/ready_to_load/pubmed/processed/pubmed26n1371.xml.gz"
SRC_DB="../biorxiv.db"
LOCAL_DB="/tmp/biorxiv_${SLURM_JOB_ID}.db"
trap 'rm -f "$LOCAL_DB"' EXIT
echo "[$(date)] Staging index -> $LOCAL_DB"
cp "$SRC_DB" "$LOCAL_DB"

clear_match_cache() {
    # Drop only the whole-result cache (match:*); keep API-response caches so
    # both runs are fast. Without this, run 2 would hit run 1's cached results.
    local n
    n=$(grep -rl '"_key": "match:' .biorxiv_cache/ 2>/dev/null | tee /tmp/mc.$$ | wc -l)
    [ "$n" -gt 0 ] && xargs -r rm -f < /tmp/mc.$$
    rm -f /tmp/mc.$$
    echo "  cleared $n match-result cache files"
}

COMMON="--biorxiv-db $LOCAL_DB --journal-preset cns --workers 4 --rate 5"

# --- Run 1: hand-tuned rules (P4 disabled) ---------------------------
echo "[$(date)] RUN 1/2 — rules (P4 disabled) ..."
clear_match_cache
BIORXIV_FINDER_MATCHER_MODEL=/nonexistent/disabled.pkl \
    python run.py "$INPUT" --out results_rules.jsonl --summary summary_rules.csv $COMMON

# --- Run 2: P4 classifier --------------------------------------------
echo "[$(date)] RUN 2/2 — P4 classifier ..."
clear_match_cache
python run.py "$INPUT" --out results_p4.jsonl --summary summary_p4.csv $COMMON

clear_match_cache  # leave the cache clean

# --- Diff -------------------------------------------------------------
echo "[$(date)] Diffing ..."
python tools/compare_results.py results_rules.jsonl results_p4.jsonl \
    --label-a rules --label-b P4

echo "[$(date)] Done."
