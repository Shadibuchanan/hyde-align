#!/bin/bash
#SBATCH -A coc
#SBATCH -J hyde-openai-full
#SBATCH -p coc-cpu,ice-cpu
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 01:30:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
umask 077
module load python/3.11.9
export HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for dataset in musique qasper; do
    target="runs/full-$dataset-openai"
    mkdir -p "$target"
    (
        flock -x 9
        pick="runs/full-$dataset-judge-source.txt"
        if [[ -s "$pick" ]]; then
            source=$(cat "$pick")
        elif [[ -s "runs/hyde-$dataset/summary.json" ]]; then
            source="runs/hyde-$dataset"
        elif [[ -s "runs/cpu-full-$dataset-hyde/summary.json" ]]; then
            source="runs/cpu-full-$dataset-hyde"
        else
            echo "No completed generation yet for $dataset"
            exit 0
        fi
        printf '%s\n' "$source" > "$pick"
        .venv/bin/python - "$source" <<'PY'
from pathlib import Path
import json, sys
p=Path(sys.argv[1])
rows=[json.loads(s) for s in (p/'hyde.jsonl').read_text().splitlines()]
assert len(rows)==len({r['question_id'] for r in rows})==100
assert all(len(r['passages'])==3 for r in rows)
PY
        reuse=()
        if [[ $dataset == musique && $source == runs/cpu-full-musique-hyde && -s runs/progress-musique-32-openai/summary.json ]]; then
            reuse=(--reuse runs/progress-musique-32-openai)
        fi
        .venv/bin/python openai_stage_a.py --hyde "$source" --output "$target" "${reuse[@]}"
        unset OPENAI_API_KEY
        if [[ -s "$target/filter-job.txt" ]]; then exit 0; fi
        sbatch --parsable filter.sbatch "$dataset" full > "$target/filter-job.txt"
    ) 9>"runs/full-$dataset-judge.lock"
done
