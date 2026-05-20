#!/bin/bash
#SBATCH --job-name=ablation
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64g
#SBATCH --time=05:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/ablation_slurm_%j.log
#SBATCH --error=logs/ablation_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Step 4: ablation of matcher modes rules / A / B / AB.
# Submit AFTER train_biencoder.slurm and train_cross_encoder.slurm finish
# (it needs models/biencoder_ft + the embedding_ft index column +
# models/cross_encoder). Submit with:  sbatch ablation.slurm

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project
PY=/home/xiangzhg/.conda/envs/biorxiv/bin/python

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

# Stage the index (with both embedding columns) on node-local disk.
LOCAL_DB="/tmp/biorxiv_${SLURM_JOB_ID}.db"
trap 'rm -f "$LOCAL_DB"' EXIT
echo "[$(date)] Staging index -> $LOCAL_DB"
cp ../biorxiv.db "$LOCAL_DB"

echo "[$(date)] Running ablation (rules / A / B / AB) ..."
$PY tools/ablation.py PreprintToPaper.csv \
    --db "$LOCAL_DB" \
    --offset 30000 --limit 2000 \
    --semantic-topk 200 \
    --out ablation_detail.csv

echo "[$(date)] Done."
