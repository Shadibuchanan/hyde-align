#!/bin/bash
set -eu
dir=runs/ice-9dc173e/creative/fusion-answers
.dense/bin/python -B "$dir/run.py" "$1" "$dir/$SLURM_JOB_ID"
exec .dense/bin/python -B "$dir/score.py" "$dir/$SLURM_JOB_ID"
