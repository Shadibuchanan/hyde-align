# Decision model and reader

From the repository root, replay the 120 Jev requests and 240 reader prompts with Python's
standard library. The script prints verified counts and estimated selector cost.

```sh
python experiments/decision-pipeline/pipeline.py
```

[`pipeline.py`](pipeline.py) reconstructs the request from the question and retrieved paragraphs.
It takes the ten frozen dense ranks from [the final observations](../../results/final/observations.jsonl)
and looks up their intact text and titles in the [full pools](../retrieval-comparison/pools.json.gz).
`selector_request` orders passages by a salted hash, hides their retrieval ranks and lists
all 252 five-label subsets. `select_context` maps the chosen display labels back to the original
paragraphs, then restores their retrieval order. An invalid choice falls back to the first five.

`verify` compares the exact Jev request bytes and reader prompt hashes with the archived
records in [decisions.jsonl](decisions.jsonl). It also ranks each set of ten archived
cross-encoder logits, checks every selected paragraph against the frozen scores, and totals
the selector's input tokens. The historical estimate charges $0.042 per million input tokens.
The estimate covers the hosted selector alone. [Original experiment implementation](https://github.com/Shadibuchanan/hyde-align/tree/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study)

For the positional control, [rotation.jsonl](rotation.jsonl) records both five-label choices
and their actual paragraph identities for each of 32 Qwen decisions. The second display moved
the first five paragraphs to the end and reassigned the labels. `verify` counts the overlapping
labels, overlapping paragraph IDs and repeated first-five choices directly.

## Optional model inference

The team wrote the request, ranking and scoring code. TypeSafe serves the pretrained Jev model.
Qwen supplies both reader models, and llama.cpp serves them through its local HTTP API.
The following commands are only needed for new predictions. For repeating the published
measurements, use the offline commands in the [project guide](../../README.md).

For Qwen, download either [the pinned 3B GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf) or [the pinned 1.5B GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) and use [llama.cpp build b12870](https://github.com/ggml-org/llama.cpp/releases/tag/b12870).
Start the server in the folder containing the weights. The example uses the 3B file.

```sh
llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --alias qwen2.5-3b-instruct-q4_k_m.gguf -ngl 0 -t 4 -tb 4 -c 8192 -b 128 -ub 64 -np 1 --no-context-shift --no-webui --no-warmup --host 127.0.0.1 --port 8080
```

With `TYPESAFE_API_KEY` in the environment, run one paid selector request and one local reader request:

```sh
python experiments/decision-pipeline/pipeline.py --live musique 2hop__124807_135019
```

The command releases the answer with the cited paragraph IDs, actual text and source documents
when all emitted labels resolve. With an empty answer, missing citation or invalid label, the
same release rule used for the saved predictions withholds the answer.
For the smaller reader, replace the model file and alias above and pass
`--reader-model qwen2.5-1.5b-instruct-q4_k_m.gguf`. Both use temperature zero, seed 9137
and a 256-token generation limit. Hosted model availability may change over time.

For a new cross-encoder scoring pass, use Python 3.11 or 3.12 with
`onnxruntime==1.23.2`, `tokenizers==0.21.4` and `numpy==1.26.4`. Download
`onnx/model.onnx` and `tokenizer.json` from the pinned
[BGE model](https://huggingface.co/BAAI/bge-reranker-base/tree/2cfc18c9415c912f9d8155881c133215df768a70)
or [MS MARCO MiniLM model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).
Place both files directly in the same local directory. The example scores the ten
question–paragraph pairs on CPU and compares the logits against the archived values.
For MiniLM, replace `bge` and the weight path.

```sh
python experiments/decision-pipeline/rerank.py bge /path/to/bge musique 2hop__124807_135019
```
