# BGE reranker replication

This run compares independent BGE passage scores with Jev's five-paragraph selections. The model, inputs, budget, scoring procedure and paired intervals were fixed before BGE scored a question. The prior MiniLM outcome motivated this replication. [Frozen protocol](protocol.md) · [Official model revision](https://huggingface.co/BAAI/bge-reranker-base/tree/2cfc18c9415c912f9d8155881c133215df768a70)

## Complete annotated support

Each row contains 60 questions. The difference is Jev minus BGE in percentage points. The exclusive columns count questions for which only the indicated selector kept the entire annotated evidence set. [Paired scores](summary.json) · [Per-question evidence](per_question.jsonl)

| Dataset | Cohort | MiniLM | BGE | Jev | All ten | Difference [95% interval] | Jev only | BGE only |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| MuSiQue | Development | 10 | 22 | 28 | 32 | +10.0 [+3.4, +17.2] | 6 | 0 |
| MuSiQue | Confirmation | 19 | 24 | 34 | 36 | +16.7 [+6.5, +28.8] | 10 | 0 |
| QASPER | Development | 32 | 30 | 33 | 34 | +5.0 [0.0, +11.3] | 3 | 0 |
| QASPER | Confirmation | 32 | 32 | 36 | 37 | +6.7 [0.0, +15.0] | 5 | 1 |

BGE retained more complete MuSiQue evidence than MiniLM in both slices. Replacing MiniLM with BGE narrowed Jev's advantage from 30.0 to 10.0 points on development and from 25.0 to 16.7 points on confirmation. Both paired intervals for Jev versus BGE on MuSiQue exclude zero. On QASPER, both intervals include zero. Two MuSiQue and eleven QASPER pairs exceeded the BGE token limit, all on confirmation. Both MuSiQue questions with a truncated pair had complete support under both BGE and Jev. [BGE versus MiniLM](bge_minus_minilm.json) · [Token counts and logits](scores.jsonl)

## Reproduce

Run these commands from this directory with Python 3.12. The fetch script resumes interrupted transfers and verifies the downloaded bytes. Inference runs locally on two CPU threads. Running the same command again reuses completed questions after checking their model, code, environment and input hashes.

```powershell
python -m pip install numpy==1.26.4 onnxruntime==1.23.2 tokenizers==0.21.4 requests==2.32.3
python -B fetch.py
python -B run.py
python -B compare_rerankers.py
```

`scores.jsonl` records the logit, token count and paragraph ID of every candidate. `selections.jsonl` records the five selected candidate positions in retrieval order. `per_question.jsonl` records reference evidence coverage, and `summary.json` contains the paired comparisons. The original MiniLM study and this replication share a scoring routine that verifies the archived Jev and first-five results for every question.
