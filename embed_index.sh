#!/bin/bash
#SBATCH --job-name=embed_index
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=10:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/embed_index_slurm_%j.log
#SBATCH --error=logs/embed_index_slurm_%j.err
#SBATCH --partition=drjieliu-l40s
#SBATCH --gpus=1


# Compute SPECTER2 abstract embeddings for the local bioRxiv/medRxiv index.
# Run AFTER tools/build_biorxiv_index.py has populated ../biorxiv.db.
#
# Submit with:  sbatch embed_index.slurm
#
# The job is idempotent — only preprints missing an embedding are processed,
# so it is safe to resubmit after a timeout or to pick up newly added rows.

set -e

module load python3.11-anaconda/2024.02
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate biorxiv
# --- Environment -----------------------------------------------------
# Adjust to your cluster's module / conda setup. The Python environment
# must have the packages in requirements.txt installed (torch with CUDA,
# transformers, adapters, numpy).
#
#   module load python cuda
#   source activate biorxiv_finder
#
# Hugging Face model cache — point at a turbo path so the ~440MB SPECTER2
# download is shared and survives between jobs.
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

python tools/embed_index.py --db ../biorxiv.db --batch-size 256 --verbose
