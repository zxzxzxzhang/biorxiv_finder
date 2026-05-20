#!/bin/bash
#SBATCH --job-name=fetch_abs
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8g
#SBATCH --time=04:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/fetch_abs_slurm_%j.log
#SBATCH --error=logs/fetch_abs_slurm_%j.err
#SBATCH --partition=drjieliu-h100

# Step 1 of the A/B plan: fetch ~30k published-article abstracts from
# EuropePMC for the cross-encoder / bi-encoder training set. CPU only
# (network-bound, no GPU). Submit with:  sbatch fetch_abstracts.slurm
#
# Output goes to the glkb_match folder (one level up): p2p_train_abstracts.jsonl

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv

echo "[$(date)] Fetching published abstracts ..."
python tools/fetch_published_abstracts.py PreprintToPaper.csv \
    --out ../p2p_train_abstracts.jsonl \
    --limit 30000 \
    --workers 12

echo "[$(date)] Done."
