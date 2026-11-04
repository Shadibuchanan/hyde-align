#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TYPESAFE_API_KEY:?set TYPESAFE_API_KEY first}"
MUSIQUE_FILE=data/musique_ans_v1.0_train.jsonl
QASPER_FILE=data/qasper-train-v0.3.json
MUSIQUE_MANIFEST=results/milestone-100/manifest.json
QASPER_MANIFEST=results/qasper-100/manifest.json

for attempt in $(seq 90); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 10; done
mkdir -p runs
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > runs/gpu.csv

python -m hyde_align.hyde --benchmark musique --input $MUSIQUE_FILE --manifest $MUSIQUE_MANIFEST --output runs/hyde-musique
python -m hyde_align.hyde --benchmark qasper --input $QASPER_FILE --manifest $QASPER_MANIFEST --output runs/hyde-qasper

[ -d runs/musique-100 ] || python -m hyde_align --input $MUSIQUE_FILE --manifest $MUSIQUE_MANIFEST --methods bm25,dense,hyde \
    --hyde-cache runs/hyde-musique/hyde.jsonl --device cuda --output runs/musique-100
[ -d runs/qasper-100 ] || python -m hyde_align --benchmark qasper --input $QASPER_FILE --manifest $QASPER_MANIFEST --methods bm25,dense,hyde \
    --hyde-cache runs/hyde-qasper/hyde.jsonl --device cuda --output runs/qasper-100

python -m hyde_align.answer --run runs/musique-100 --output runs/musique-100-answers
python -m hyde_align.answer --run runs/qasper-100 --output runs/qasper-100-answers

python -m hyde_align.stage_a --hyde runs/hyde-musique --output runs/stage-a-musique
python -m hyde_align.stage_a --hyde runs/hyde-qasper --output runs/stage-a-qasper

[ -d runs/musique-100-stage-a ] || python -m hyde_align --input $MUSIQUE_FILE --manifest $MUSIQUE_MANIFEST --methods hyde \
    --hyde-cache runs/stage-a-musique/hyde.jsonl --device cuda --output runs/musique-100-stage-a
[ -d runs/qasper-100-stage-a ] || python -m hyde_align --benchmark qasper --input $QASPER_FILE --manifest $QASPER_MANIFEST --methods hyde \
    --hyde-cache runs/stage-a-qasper/hyde.jsonl --device cuda --output runs/qasper-100-stage-a
