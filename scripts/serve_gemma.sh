#!/bin/bash
set -euo pipefail
vllm serve google/gemma-3-4b-it --revision 093f9f388b31de276ce2de164bdc2081324b9767 \
    --dtype bfloat16 --max-model-len 8192 \
    --gpu-memory-utilization 0.6 --guided-decoding-backend xgrammar --guided-decoding-disable-any-whitespace --host 127.0.0.1 --port 8000
