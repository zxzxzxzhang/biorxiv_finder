#!/bin/bash
#SBATCH --job-name=train_B
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=03:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/train_B_slurm_%j.log
#SBATCH --error=logs/train_B_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Step 2: fine-tune the bi-encoder (Plan B), then re-embed the local index
# into the `embedding_ft` column. Submit with:  sbatch train_biencoder.slurm

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

echo "[$(date)] Fine-tuning bi-encoder (B) ..."
/home/xiangzhg/.conda/envs/biorxiv/bin/python tools/train_biencoder.py ../p2p_train_abstracts.jsonl \
    --out models/biencoder_ft --epochs 3 --batch-size 32

echo "[$(date)] Re-embedding the index into embedding_ft ..."
/home/xiangzhg/.conda/envs/biorxiv/bin/python tools/embed_index.py --db ../biorxiv.db \
    --column embedding_ft --model models/biencoder_ft --batch-size 256 --verbose

echo "[$(date)] Done."
