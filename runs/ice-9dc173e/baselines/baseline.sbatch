#!/bin/bash
#SBATCH -J hyde-bm25
#SBATCH -A coc
#SBATCH -p coc-cpu,ice-cpu
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:15:00
#SBATCH -o runs/%x-%j.log
set -euo pipefail
module load python/3.11.9
source .venv/bin/activate
python -m pytest -q
python -m hyde_align --benchmark qasper --input data/qasper-train-v0.3.json --manifest results/qasper-100/manifest.json --methods bm25 --output runs/qasper-bm25
python -m hyde_align --benchmark musique --input data/musique_ans_v1.0_train.jsonl --manifest results/milestone-100/manifest.json --methods bm25 --output runs/musique-bm25
