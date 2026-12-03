#!/bin/bash
set -euo pipefail
module load python/3.11.9
export UV_CACHE_DIR=$PWD/.uv-cache HF_HOME=$PWD/hub
uv pip install --python .venv/bin/python -e '.[test]'
curl -fsSL --retry 2 https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz -o data/qasper.tgz
tar -tzf data/qasper.tgz
tar -xzOf data/qasper.tgz --wildcards '*qasper-train-v0.3.json' > data/qasper-train-v0.3.json
url=$(.venv/bin/python -c "import json; print(json.load(open('results/milestone-100/manifest.json'))['source']['provenance']['download_url'])")
curl -fsSL --retry 2 "$url" -o data/musique_ans_v1.0_train.jsonl
sha256sum data/*.json*
