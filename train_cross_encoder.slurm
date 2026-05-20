#!/bin/bash
#SBATCH --job-name=train_A
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=03:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/train_A_slurm_%j.log
#SBATCH --error=logs/train_A_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Step 3: build the cross-encoder (A) training pairs, then train it.
# Submit with:  sbatch train_cross_encoder.slurm

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

# Stage the index on node-local disk for the candidate-text lookups.
LOCAL_DB="/tmp/biorxiv_${SLURM_JOB_ID}.db"
trap 'rm -f "$LOCAL_DB"' EXIT
echo "[$(date)] Staging index -> $LOCAL_DB"
cp ../biorxiv.db "$LOCAL_DB"

echo "[$(date)] Building cross-encoder training pairs ..."
/home/xiangzhg/.conda/envs/biorxiv/bin/python tools/build_pair_dataset.py \
    --abstracts ../p2p_train_abstracts.jsonl \
    --features matcher_features.csv \
    --db "$LOCAL_DB" \
    --out pair_dataset.jsonl

echo "[$(date)] Training cross-encoder (A) ..."
/home/xiangzhg/.conda/envs/biorxiv/bin/python tools/train_cross_encoder.py pair_dataset.jsonl \
    --out models/cross_encoder --epochs 3 --batch-size 32

echo "[$(date)] Done."
