#!/bin/bash
#SBATCH --job-name=cmp_modes
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=05:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/cmp_modes_slurm_%j.log
#SBATCH --error=logs/cmp_modes_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Validate matcher mode A vs the rules baseline on the REAL ~932-article CNS
# PubMed input (no ground truth — the diff is for manual inspection, the way
# compare_p4 was). Confirms whether A's ablation win transfers to real data.
# Submit with:  sbatch compare_modes.slurm

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project
PY=/home/xiangzhg/.conda/envs/biorxiv/bin/python

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

INPUT="/nfs/turbo/umms-drjieliu/proj/glkb_automatic_pipeline/literalgraph/staging_area/ready_to_load/pubmed/processed/pubmed26n1371.xml.gz"
LOCAL_DB="/tmp/biorxiv_${SLURM_JOB_ID}.db"
trap 'rm -f "$LOCAL_DB"' EXIT
echo "[$(date)] Staging index -> $LOCAL_DB"
cp ../biorxiv.db "$LOCAL_DB"

# Drop stale whole-result cache (match:*). The cache key includes the matcher
# mode, so the two runs below do NOT collide — one clear up front is enough.
n=$(grep -rl '"_key": "match:' .biorxiv_cache/ 2>/dev/null | tee /tmp/mc.$$ | wc -l)
[ "$n" -gt 0 ] && xargs -r rm -f < /tmp/mc.$$ ; rm -f /tmp/mc.$$
echo "  cleared $n match-result cache files"

COMMON="--biorxiv-db $LOCAL_DB --journal-preset cns --workers 4 --rate 5"

echo "[$(date)] RUN 1/2 — matcher-mode rules ..."
$PY run.py "$INPUT" --out results_rules.jsonl --summary summary_rules.csv \
    --matcher-mode rules $COMMON

echo "[$(date)] RUN 2/2 — matcher-mode A (cross-encoder) ..."
$PY run.py "$INPUT" --out results_A.jsonl --summary summary_A.csv \
    --matcher-mode A $COMMON

echo "[$(date)] Diffing rules vs A ..."
$PY tools/compare_results.py results_rules.jsonl results_A.jsonl \
    --label-a rules --label-b A

echo "[$(date)] Done."
