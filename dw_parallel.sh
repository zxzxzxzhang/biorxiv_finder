#!/bin/bash
#SBATCH --job-name=eval_db
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=05:00:00
#SBATCH --account=drjieliu99
#SBATCH --partition=standard
#SBATCH --output=rxivdw_slurm_%j.log
#SBATCH --error=rxivdw_slurm_%j.err

set -e

python tools/check_integrity.py     --db ../biorxiv.db
