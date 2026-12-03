#!/bin/bash
#SBATCH -A coc
#SBATCH -J hyde-cpu-full
#SBATCH -p coc-cpu,ice-cpu
#SBATCH -c 8
#SBATCH --mem=44G
#SBATCH -t 08:00:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
module load python/3.11.9
export HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/src
.serve/bin/python -u cpu_full.py
for d in musique qasper; do
    if [[ ! -s runs/cpu-full-$d-hyde/summary.json ]]; then continue; fi
    if [[ $d = qasper ]]; then input=data/qasper-train-v0.3.json; manifest=results/qasper-100/manifest.json; else input=data/musique_ans_v1.0_train.jsonl; manifest=results/milestone-100/manifest.json; fi
    .dense/bin/python -m hyde_align --benchmark "$d" --input "$input" --manifest "$manifest" --methods hyde --device cpu --embedding-cache "$PWD/embeddings" --hyde-cache "runs/cpu-full-$d-hyde/hyde.jsonl" --output "runs/cpu-full-$d-raw"
done
