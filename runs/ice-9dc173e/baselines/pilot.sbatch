#!/bin/bash
#SBATCH -J hyde-pilot
#SBATCH -A coc
#SBATCH -p ice-cpu,coc-cpu
#SBATCH -C cpu-gnr
#SBATCH -c 12
#SBATCH --mem=35G
#SBATCH -t 00:35:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
module load python/3.11.9
export HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/src
.serve/bin/python cpu_pilot.py
for d in musique qasper; do
    if [[ $d = qasper ]]; then input=data/qasper-train-v0.3.json; manifest=results/qasper-100/manifest.json; else input=data/musique_ans_v1.0_train.jsonl; manifest=results/milestone-100/manifest.json; fi
    .dense/bin/python -m hyde_align --benchmark "$d" --input "$input" --manifest "$manifest" --methods bm25,dense,hyde --smoke-size 3 --device cpu --embedding-cache "$PWD/embeddings" --hyde-cache "runs/pilot-$d-hyde/hyde.jsonl" --output "runs/pilot-$d-raw"
done
