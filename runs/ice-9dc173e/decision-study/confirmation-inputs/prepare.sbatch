#!/bin/bash
#SBATCH -J stage-b-confirm-dense
#SBATCH -A coc
#SBATCH -p coc-cpu,ice-cpu
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 00:30:00
#SBATCH -o runs/ice-9dc173e/decision-study/confirmation-inputs/job-%j.log
set -euo pipefail
module load python/3.11.9
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_CACHE="$PWD/model-hub" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
source .dense/bin/activate
python runs/ice-9dc173e/decision-study/confirmation-inputs/prepare.py "$1"
python runs/ice-9dc173e/decision-study/confirmation-inputs/verify_export.py "$1"
