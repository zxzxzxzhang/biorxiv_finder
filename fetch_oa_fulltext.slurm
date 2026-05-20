#!/bin/bash
#SBATCH --job-name=fetch_oa
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xiangzhg@umich.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8g
#SBATCH --time=02:00:00
#SBATCH --account=drjieliu
#SBATCH --output=logs/fetch_oa_%j.log
#SBATCH --error=logs/fetch_oa_%j.err
#SBATCH --partition=drjieliu-h100

# Layer 3 — fetch the OA URLs from Layer 2 and extract text.
# 148 OA URLs at 3 req/s ≈ ~50 s wall on the wire; PDF/HTML parsing dominates.

set -e
cd /nfs/turbo/umms-drjieliu/proj/glkb_match/biorxiv_finder_project

PY=/home/xiangzhg/.conda/envs/biorxiv/bin/python

echo "[$(date)] Fetching OA full text ..."
$PY tools/fetch_oa_fulltext.py \
    --input unpaywall_oa_cns.jsonl \
    --raw-dir /nfs/turbo/umms-drjieliu/proj/glkb_match/data/fulltext_raw \
    --text-dir /nfs/turbo/umms-drjieliu/proj/glkb_match/data/fulltext_text \
    --results fetch_oa_results.jsonl \
    --failures fetch_failures.jsonl \
    --rate 3

echo "[$(date)] Summary:"
$PY -c "
import json
results=[json.loads(l) for l in open('fetch_oa_results.jsonl') if l.strip()]
fmts={}
chars=0
for r in results:
    f=r.get('fmt','?'); fmts[f]=fmts.get(f,0)+1
    chars+=r.get('n_chars',0)
print(f'  fetched ok        : {len(results)}')
print(f'  formats           : {fmts}')
print(f'  total chars text  : {chars:,}')
print(f'  avg chars/article : {chars//max(len(results),1):,}')
fails=[json.loads(l) for l in open('fetch_failures.jsonl') if l.strip()]
from collections import Counter
cls=Counter()
for f in fails:
    cls[(f.get('error','').split(' ',1)[0] or 'unk')[:30]]+=1
print(f'  failures          : {len(fails)}')
for k,v in cls.most_common():
    print(f'    {k:30s}: {v}')
"

echo "[$(date)] Done."
