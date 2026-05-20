#!/bin/bash
#SBATCH --job-name=eval_p2p
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=08:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/eval_p2p_slurm_%j.log
#SBATCH --error=logs/eval_p2p_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Evaluate Step 6 fuzzy-layer recall/precision against the PreprintToPaper
# dataset (ground truth). Submit with:  sbatch eval.slurm
#
# Prerequisite — download the dataset CSV from Zenodo first:
#   https://zenodo.org/records/17992421
# then set DATASET below to the downloaded file.

set -e

cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv

export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

# --- Paths -----------------------------------------------------------
DATASET="PreprintToPaper.csv"             # main file from Zenodo 17992421
SRC_DB="../biorxiv.db"

# The index lives on turbo NFS, which is ~96% full and heavily contended by
# other jobs — per-query SQLite reads there are pathologically slow. Stage a
# copy on node-local /tmp (fast XFS) and query that instead.
LOCAL_DB="/tmp/biorxiv_${SLURM_JOB_ID}.db"
trap 'rm -f "$LOCAL_DB"' EXIT
echo "[$(date)] Staging index to node-local disk: $SRC_DB -> $LOCAL_DB"
cp "$SRC_DB" "$LOCAL_DB"
echo "[$(date)] Stage done ($(du -h "$LOCAL_DB" | cut -f1))."

# Abstracts ARE fetched (EuropePMC, per-DOI, wall-clock capped + cached) so
#   the article vector is title+abstract — the real measurement, not the
#   title-only floor. Pass --no-fetch-abstracts for the quick floor instead.
# --seed 1: a sample DISJOINT from the P4 training set (built with seed 0),
#   so this end-to-end run is an honest check of the integrated classifier.
echo "[$(date)] Starting PreprintToPaper evaluation ..."
python tools/eval_with_preprinttopaper.py "$DATASET" \
    --db "$LOCAL_DB" \
    --out eval_detail.csv \
    --semantic-topk 200 \
    --limit 5000 --shuffle --seed 1

echo "[$(date)] Done."
