#!/bin/bash
#SBATCH -A coc
#SBATCH -J hyde-filter
#SBATCH -p ice-cpu,coc-cpu
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 00:35:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
module load python/3.11.9
export HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
dataset=$1
size=$2
args=()
if [[ $size == pilot ]]; then args+=(--smoke-size 3); fi
if [[ $dataset == qasper ]]; then
    input=data/qasper-train-v0.3.json
    manifest=results/qasper-100/manifest.json
else
    input=data/musique_ans_v1.0_train.jsonl
    manifest=results/milestone-100/manifest.json
fi
.dense/bin/python -m hyde_align --benchmark "$dataset" --input "$input" --manifest "$manifest" \
    --methods hyde --device cpu --embedding-cache "$PWD/embeddings" \
    --hyde-cache "runs/$size-$dataset-openai/hyde.jsonl" \
    --output "runs/$size-$dataset-filtered-$SLURM_JOB_ID" "${args[@]}"
if [[ $size == full ]]; then
    source=$(cat "runs/full-$dataset-judge-source.txt")
    if [[ $source == runs/cpu-full-* ]]; then
        raw="runs/cpu-full-$dataset-raw"
    else
        raw=$(find runs -path "runs/$dataset-comparison-*/summary.json" -type f -printf '%h\n' | sort | head -1)
    fi
    if [[ -z $raw || ! -s "$raw/summary.json" ]]; then
        raw="runs/full-$dataset-raw-$SLURM_JOB_ID"
        .dense/bin/python -m hyde_align --benchmark "$dataset" --input "$input" --manifest "$manifest" \
            --methods hyde --device cpu --embedding-cache "$PWD/embeddings" \
            --hyde-cache "$source/hyde.jsonl" --output "$raw"
    fi
    .venv/bin/python compare_full.py "$raw" "runs/full-$dataset-filtered-$SLURM_JOB_ID" \
        "runs/full-$dataset-openai" "runs/full-$dataset-comparison.json"
fi
