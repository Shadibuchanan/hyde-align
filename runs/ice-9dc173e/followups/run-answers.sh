#!/bin/bash
set -euo pipefail
url=$1
dir=runs/ice-9dc173e/followups
.dense/bin/python "$dir/answer_control.py" --root . --output "$dir/answer-results" \
    --url "$url" --datasets musique qasper --raw-mode repeat-changed --server-config "$dir/answers.sbatch"
.dense/bin/python "$dir/report.py" --require-complete
