#!/bin/bash
#SBATCH -J hyde-dense
#SBATCH -A coc
#SBATCH -p coc-cpu,ice-cpu
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 00:45:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
module load python/3.11.9
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1
source .dense/bin/activate
for dataset in qasper musique; do
    if [[ $dataset = qasper ]]; then input=data/qasper-train-v0.3.json; manifest=results/qasper-100/manifest.json; else input=data/musique_ans_v1.0_train.jsonl; manifest=results/milestone-100/manifest.json; fi
    python -m hyde_align --benchmark "$dataset" --input "$input" --manifest "$manifest" --methods dense --device cpu --embedding-cache "$PWD/embeddings" --output "runs/$dataset-dense"
done
