#!/bin/bash
#SBATCH --job-name=compare_llm
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48g
#SBATCH --time=04:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/compare_llm_slurm_%j.log
#SBATCH --error=logs/compare_llm_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Option 3 — zero-shot LLM rescue, validated on the real 932-article CNS data.
# 3 passes (two conda envs):
#   1. build_llm_tasks.py  (env biorxiv) — retrieve candidates for rule-misses
#   2. llm_rescue.py       (env biollmj) — Qwen3.5-9B judges each pair
#   3. apply + compare     — merge verdicts, diff vs the rules baseline
# Submit with:  sbatch compare_llm.slurm

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

PY_BIORXIV=/home/xiangzhg/.conda/envs/biorxiv/bin/python
PY_BIOLLMJ=/home/xiangzhg/.conda/envs/biollmj/bin/python
INPUT="/nfs/turbo/umms-drjieliu/proj/glkb_automatic_pipeline/literalgraph/staging_area/ready_to_load/pubmed/processed/pubmed26n1371.xml.gz"

LOCAL_DB="/tmp/biorxiv_${SLURM_JOB_ID}.db"
trap 'rm -f "$LOCAL_DB"' EXIT
echo "[$(date)] Staging index -> $LOCAL_DB"
cp ../biorxiv.db "$LOCAL_DB"

echo "[$(date)] PASS 1/3 — build LLM tasks (env biorxiv) ..."
$PY_BIORXIV tools/build_llm_tasks.py "$INPUT" \
    --db "$LOCAL_DB" --rules-results results_rules.jsonl \
    --out llm_tasks.jsonl --topk 5

echo "[$(date)] PASS 2/3 — LLM judge with Qwen3.5-9B (env biollmj) ..."
$PY_BIOLLMJ tools/llm_rescue.py llm_tasks.jsonl \
    --out llm_verdicts.jsonl --model Qwen/Qwen3.5-9B --batch-size 16

echo "[$(date)] PASS 3/3 — merge verdicts + diff vs rules ..."
$PY_BIORXIV tools/apply_llm_verdicts.py \
    --rules results_rules.jsonl --verdicts llm_verdicts.jsonl \
    --db "$LOCAL_DB" --out results_llm.jsonl
$PY_BIORXIV tools/compare_results.py results_rules.jsonl results_llm.jsonl \
    --label-a rules --label-b rules+llm

echo "[$(date)] Done."
