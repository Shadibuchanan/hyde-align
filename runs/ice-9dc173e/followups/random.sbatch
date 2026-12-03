#!/bin/bash
#SBATCH -J hyde-random-ctrl
#SBATCH -A coc
#SBATCH -p ice-cpu,coc-cpu
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 00:25:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
module load python/3.11.9
export PYTHONPATH=$PWD/src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_CACHE=$PWD/model-hub HF_HUB_OFFLINE=1
dir=runs/ice-9dc173e/followups
.dense/bin/python "$dir/random_control.py" --output "$dir/random-control-results"
