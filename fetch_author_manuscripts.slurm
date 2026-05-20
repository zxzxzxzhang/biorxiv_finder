#!/bin/bash
#SBATCH --job-name=fetch_manuscripts
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4g
#SBATCH --time=01:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/fetch_manuscripts_%j.log
#SBATCH --error=logs/fetch_manuscripts_%j.err
#SBATCH --partition=standard

# Layer 1 — fetch PMC Author Manuscript JATS XML for the CNS pmc_non_oa set
# via efetch (db=pmc). ~92 articles at 3/s ≈ 30 s on the wire; trivial.
# Idempotent: skips already-fetched PMCIDs on disk.

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

PY=/home/xiangzhg/.conda/envs/biorxiv/bin/python

echo "[$(date)] Fetching PMC Author Manuscript XML ..."
$PY tools/fetch_author_manuscripts.py \
    --audit fulltext_audit_cns.jsonl \
    --out manuscript_join_cns.jsonl \
    --dir /nfs/turbo/umms-drjieliu/proj/glkb_match/data/pmc_manuscripts \
    --rate 3

echo "[$(date)] Done."
