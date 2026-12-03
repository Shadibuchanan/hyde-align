# Does selecting evidence with Jev improve RAG answers?

On MuSiQue, Jev gave the reader all the supporting evidence on 10 more questions than BGE.
The 3B reader also earned more partial credit with Jev, although exact answers were rare.
On QASPER, the evidence gain was smaller and the reader showed no clear answer-quality gain.

## Evidence selection

Each method chose five of the same ten retrieved passages for each confirmation question.
Ordinary retrieval kept the first five. The MiniLM and BGE rerankers scored passages individually.
Jev selected five passages together. A selection counted as complete when it included every
paragraph in at least one annotated support set.

| Dataset | Questions | Ordinary retrieval | MS MARCO MiniLM | BGE | Jev |
| --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue | 60 | 18 | 19 | 24 | 34 |
| QASPER | 60 | 23 | 32 | 32 | 36 |

On MuSiQue, Jev kept the evidence for every question where BGE had a complete set.

## Answer quality

The same Qwen reader answered each question twice, once with BGE's passages and once with Jev's.
Exact match compares the normalized prediction with the reference answers. Token F1 gives partial
credit for overlapping words. The table shows the change in mean F1 in percentage points.
The 95% intervals resample paired question families for MuSiQue and papers for QASPER.

| Dataset | Qwen reader | BGE exact | Jev exact | Jev minus BGE F1 (95% interval) |
| --- | --- | ---: | ---: | ---: |
| MuSiQue | 1.5B | 9/60 | 12/60 | +7.10 (−3.33 to +18.00) |
| MuSiQue | 3B | 0/60 | 2/60 | +6.84 (+1.97 to +12.46) |
| QASPER | 1.5B | 7/60 | 7/60 | −0.06 (−1.84 to +2.03) |
| QASPER | 3B | 3/60 | 3/60 | +0.17 (−5.40 to +6.17) |

These reader comparisons reused saved Jev selections on previously studied questions.
Generalization to new question families remains open.

## Review the measurements

The [paired scores](confirmation.csv) contain one row per confirmation question. Sum each
`*_complete` or `*_exact_match` column within a dataset to reproduce the counts. To reproduce
an F1 difference, subtract BGE's mean F1 from Jev's for the same reader and multiply by 100.

## Reproduce the results

From the repository root, use a separate Python environment for the analysis. The following
PowerShell commands use Python 3.14, the version used to verify this replay.

```powershell
py -3.14 -m venv runs/final-env
runs/final-env\Scripts\python -m pip install -r results/final/requirements.txt
runs/final-env\Scripts\python results/final/reproduce.py --output runs/final-replay
git diff --no-index -- results/final/summary.json runs/final-replay/summary.json
```

On macOS or Linux, create the environment with `python3.14 -m venv runs/final-env` and use
`runs/final-env/bin/python` for both Python commands. A matching summary produces an empty diff.

The [frozen observations](observations.jsonl) contain the ten candidate paragraph IDs, gold
support sets, five IDs chosen by each method, reference answers and four saved reader predictions
per question. Paragraph IDs are local to a question. The replay verifies the input hash in the
[manifest](manifest.json), scores each prediction against all references and retains the best
exact match and token F1. It then resamples question groups 20,000 times using seed 9137.
Scoring runs offline on CPU using saved selections and predictions.

The script writes [question-level scores](confirmation.csv), a [summary](summary.json), the
[evidence chart](evidence.png) and the [answer-F1 chart](answer-f1.png). Mean F1 is a fraction
in the summary. Differences and interval bounds are in percentage points.

The [archived full report](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/overnight/closing-report.md)
links to the protocols, raw predictions, figures, and follow-up experiments.
