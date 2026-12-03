#!/bin/bash
#SBATCH -J hyde-gemma
#SBATCH -A coc
#SBATCH -p coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="A40|gpu-l40s|gpu-a100|gpu-h100|gpu-h200"
#SBATCH -c 6
#SBATCH --mem=56G
#SBATCH -t 02:00:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
module load python/3.11.9
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=$PWD/.vllm-cache
port=$((20000 + SLURM_JOB_ID % 20000))
url=http://127.0.0.1:$port
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
.serve/bin/vllm serve google/gemma-3-4b-it --revision 093f9f388b31de276ce2de164bdc2081324b9767 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.6 --guided-decoding-backend xgrammar --guided-decoding-disable-any-whitespace --host 127.0.0.1 --port "$port" >"runs/vllm-$SLURM_JOB_ID.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for tick in $(seq 180); do curl -sf "$url/health" >/dev/null && break; kill -0 "$server" || exit 1; sleep 5; done
curl -fsS "$url/health"
for dataset in musique qasper; do
    if [[ $dataset = qasper ]]; then input=data/qasper-train-v0.3.json; manifest=results/qasper-100/manifest.json; else input=data/musique_ans_v1.0_train.jsonl; manifest=results/milestone-100/manifest.json; fi
    .dense/bin/python -m hyde_align.hyde --benchmark "$dataset" --input "$input" --manifest "$manifest" --output "runs/hyde-$dataset" --url "$url"
    .dense/bin/python -m hyde_align --benchmark "$dataset" --input "$input" --manifest "$manifest" --methods bm25,dense,hyde --device cpu --embedding-cache "$PWD/embeddings-gemma" --hyde-cache "runs/hyde-$dataset/hyde.jsonl" --output "runs/$dataset-comparison-$SLURM_JOB_ID"
    .dense/bin/python -m hyde_align.answer --run "runs/$dataset-comparison-$SLURM_JOB_ID" --output "runs/$dataset-answers" --url "$url"
done
