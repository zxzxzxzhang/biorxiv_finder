#!/bin/bash
#SBATCH --job-name=fulltext_test
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=03:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/fulltext_test_slurm_%j.log
#SBATCH --error=logs/fulltext_test_slurm_%j.err
#SBATCH --partition=drjieliu-h100
#SBATCH --gpus=1

# Full-text audit on the CNS subset of pubmed26n1371.xml.gz.
#   Pass 1 (tag) run separately on login node -> fulltext_audit_cns.jsonl.
#   Pass 2: biorxiv_finder rules + Step 4 (EuropePMC, all 34 preprint sources)
#   Pass 3: preprint recall on the articles NOT in PMC OA
#   Pass 4: delta vs the prior CNS rules-only baseline (results_rules.jsonl)
# Submit with:  sbatch fulltext_test.slurm

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project
export HF_HOME="${HF_HOME:-/nfs/turbo/umms-drjieliu/proj/glkb_match/.hf_cache}"

PY=/home/xiangzhg/.conda/envs/biorxiv/bin/python
INPUT="/nfs/turbo/umms-drjieliu/proj/glkb_automatic_pipeline/literalgraph/staging_area/ready_to_load/pubmed/processed/pubmed26n1371.xml.gz"

LOCAL_DB="/tmp/biorxiv_${SLURM_JOB_ID}.db"
trap 'rm -f "$LOCAL_DB"' EXIT
echo "[$(date)] Staging index -> $LOCAL_DB"
cp ../biorxiv.db "$LOCAL_DB"

echo "[$(date)] PASS 2/3 — preprint matcher (rules + Step 4 multi-source, ALL servers) on CNS ..."
$PY run.py "$INPUT" \
    --biorxiv-db "$LOCAL_DB" --matcher-mode rules --keep-step4 \
    --journal-preset cns \
    --out results_fulltext_cns_s4v3.jsonl --summary summary_fulltext_cns_s4v3.csv \
    --workers 6 --rate 8 --progress-every 100

echo "[$(date)] PASS 3/3 — preprint recall on non-PMC-OA CNS articles ..."
$PY tools/fulltext_audit.py join \
    --audit fulltext_audit_cns.jsonl --results results_fulltext_cns_s4v3.jsonl

echo "[$(date)] Step 4 hits by preprint server + delta vs prior runs ..."
$PY -c "
import json
from collections import Counter
SERVERS={'10.1101':'bioRxiv/medRxiv','10.21203':'Research Square','10.48550':'arXiv',
        '10.26434':'ChemRxiv','10.20944':'Preprints.org','10.22541':'Authorea',
        '10.2139':'SSRN','10.31219':'OSF','10.31234':'PsyArXiv',
        '10.32942':'EarthArXiv','10.12688':'F1000','10.32388':'Qeios','10.36227':'TechRxiv'}
def srv(doi):
    if not doi: return '-'
    for p,n in SERVERS.items():
        if doi.startswith(p): return n
    return f'other ({doi.split(chr(47))[0]})'

rules={d['pmid']:d for d in (json.loads(l) for l in open('results_rules.jsonl')) if d}
s4v2 ={d['pmid']:d for d in (json.loads(l) for l in open('results_fulltext_cns_s4v2.jsonl')) if d}
new  ={d['pmid']:d for d in (json.loads(l) for l in open('results_fulltext_cns_s4v3.jsonl')) if d}

print('=== Step 4 hits in this run, by preprint server ===')
by_srv=Counter()
for d in new.values():
    if d.get('matched_via')=='title_match' and d.get('found'):
        by_srv[srv(d.get('biorxiv_doi',''))]+=1
for s,n in by_srv.most_common():
    print(f'  {s:25s}: {n}')
print(f'  TOTAL Step 4 hits         : {sum(by_srv.values())}')

shared = set(rules) & set(new)
new_found=sum(1 for p in shared if new[p].get('found'))
rules_found=sum(1 for p in shared if rules[p].get('found'))
gain=[p for p in shared if new[p].get('found') and not rules[p].get('found')]
loss=[p for p in shared if rules[p].get('found') and not new[p].get('found')]
print(f'\n=== vs rules-only ({len(shared)} shared) ===')
print(f'  rules-only found              : {rules_found}')
print(f'  rules+Step4 (multi-src) found : {new_found}')
print(f'  newly found                   : {len(gain)}')
print(f'  lost                          : {len(loss)}')
if gain:
    print('  --- new hits (not found by rules-only) ---')
    for p in gain[:30]:
        d=new[p]; print(f'    {p}  via={d.get(chr(109)+chr(97)+chr(116)+chr(99)+chr(104)+chr(101)+chr(100)+chr(95)+chr(118)+chr(105)+chr(97)):14s} server={d.get(chr(115)+chr(101)+chr(114)+chr(118)+chr(101)+chr(114)):16s} doi={d.get(chr(98)+chr(105)+chr(111)+chr(114)+chr(120)+chr(105)+chr(118)+chr(95)+chr(100)+chr(111)+chr(105))}')

s4v2_found=sum(1 for p in s4v2 if s4v2[p].get('found'))
arf3='41507605'
print(f'\n=== vs prior multi-source Step-4 (no published_doi check) ===')
print(f'  multi-src Step4 only       : {s4v2_found} found')
print(f'  multi-src + A + B + L3     : {new_found} found  ({new_found-s4v2_found:+d})')
# Confirm the ARF3 false positive is now rejected
prev_arf3 = s4v2.get(arf3,{})
new_arf3 = new.get(arf3,{})
print(f'  ARF3 (PMID {arf3}): prev found={prev_arf3.get(chr(102)+chr(111)+chr(117)+chr(110)+chr(100))} doi={prev_arf3.get(chr(98)+chr(105)+chr(111)+chr(114)+chr(120)+chr(105)+chr(118)+chr(95)+chr(100)+chr(111)+chr(105))}')
print(f'              now found={new_arf3.get(chr(102)+chr(111)+chr(117)+chr(110)+chr(100))} doi={new_arf3.get(chr(98)+chr(105)+chr(111)+chr(114)+chr(120)+chr(105)+chr(118)+chr(95)+chr(100)+chr(111)+chr(105))}')
"

echo "[$(date)] Done."
