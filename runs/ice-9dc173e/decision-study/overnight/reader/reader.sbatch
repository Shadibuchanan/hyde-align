#!/bin/bash
#SBATCH -J study-reader
#SBATCH -A coc
#SBATCH -p coc-gpu,ice-gpu,ice-bw-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="A40|gpu-l40s|gpu-a100|gpu-h100|gpu-h200|gpu-rtxpro-blackwell"
#SBATCH --prefer=gpu-rtxpro-blackwell
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 00:50:00
#SBATCH --time-min=00:12:00
#SBATCH -o runs/ice-9dc173e/decision-study/overnight/reader/%x-%j.log
set -euo pipefail
if [[ -z ${READER_DEADLINE_GUARD:-} ]]; then
    seconds_left=$(( $(date -ud '2026-12-01T16:04:00Z' +%s) - $(date -u +%s) ))
    (( seconds_left > 0 )) || exit 124
    export READER_DEADLINE_GUARD=1
    exec timeout --kill-after=10s "${seconds_left}s" bash "$0" "$@"
fi
module load python/3.11.9
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=$PWD/.vllm-cache
dir=runs/ice-9dc173e/decision-study/overnight/reader
batch=$1
exec 9>"$dir/batches/$batch/reader.lock"
flock -n 9 || { echo "This reader batch is already running"; exit 1; }
.dense/bin/python -B "$dir/infer.py" "$batch"
port=$((20000 + SLURM_JOB_ID % 20000))
url=http://127.0.0.1:$port
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
.serve-cu128/bin/vllm serve google/gemma-3-4b-it --revision 093f9f388b31de276ce2de164bdc2081324b9767 \
    --enforce-eager --max-num-seqs 6 --limit-mm-per-prompt '{"image":0}' --dtype bfloat16 --max-model-len 8192 \
    --gpu-memory-utilization 0.6 --guided-decoding-backend xgrammar --guided-decoding-disable-any-whitespace \
    --host 127.0.0.1 --port "$port" >"$dir/vllm-$SLURM_JOB_ID.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for tick in $(seq 180); do
    if curl -fs "$url/health" >/dev/null; then break; fi
    kill -0 "$server"
    sleep 4
done

curl -fsS "$url/version"
.dense/bin/python -B "$dir/infer.py" "$batch" --url "$url"
