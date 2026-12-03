# Reader citations on the confirmation questions

For each of 120 questions, Qwen2.5-1.5B and 3B answered once with Jev's passages and once
with BGE's. The two selectors sometimes gave a reader identical prompts. The 480 scored
conditions use 468 distinct model-and-prompt completions.

```sh
python experiments/answer-provenance/replay.py --output runs/provenance-replay
```

The standard-library replay reads the [saved response bodies](responses.jsonl) and
[paragraph catalog](sources.jsonl). Each request lists the five paragraphs in prompt order.
It reconstructs and hashes the complete prompt before interpreting a label. For example,
`[P3]` refers to that request's third paragraph. Case-sensitive `Pn` and `[Pn]` labels are
accepted for n = 1 through 5. Extra prose, out-of-range numbers and other formats are recorded
as invalid. Every parsed prediction is checked against the [confirmation observations](../../results/final/observations.jsonl).

[answers.jsonl](answers.jsonl) contains one row for each reader, selector and question. Raw
predictions remain available alongside their status, emitted labels, resolved paragraph IDs
and scoring results. The citation-required output is the `source_linked_answer` field. A
nonempty answer with at least one citation and all labels resolvable includes each cited chunk
and source document. Otherwise the field is null and the release withholds the answer.
Follow a paragraph ID into the catalog for the actual text. For MuSiQue the document is the
source article title. For QASPER it is the paper ID, and the catalog also gives the paper
title and section. Complete citation coverage requires a nonempty answer whose cited IDs
contain every paragraph in at least one gold support set. A resolvable citation can still
give irrelevant or incomplete evidence.

The [summary](summary.json) uses all 60 questions per dataset when scoring exact matches and
mean F1, including withheld responses as empty predictions. For the 3B Jev reader:

| Dataset | Raw answers | Released | Complete citations | Exact, raw/released | Mean F1 (%), raw/released |
| --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue | 29 | 26 | 1 | 2/2 | 9.66/9.32 |
| QASPER | 31 | 31 | 15 | 3/3 | 17.37/17.37 |

QASPER question `f697d00a82750b14376fe20a5a2b249e98bebe9b` asks which architecture
segments sentences. The 3B Jev reader answered “Bi-LSTM-CRF” and cited
`qasper:1908.01294:p3`, where the authors describe adopting that model. This citation
covers the annotated evidence. For MuSiQue question `3hop1__462960_160545_34751`, the
same reader gave the reference answer “1941.” It cited only paragraph 0 of this question,
from *Pacific War*. That passage describes Thailand's alliance with Japan in 1941.
It does not establish Pao Sarasin's birthplace, which is also needed for this question.

We implemented prompt checking, source resolution, the release filter and the provenance
evaluation. Qwen generated the answers and citations. The datasets supplied the passages,
document information, references and evidence annotations. The optional
[exporter](export.py) reproduces the compact inputs from the
[original archive](https://github.com/Shadibuchanan/hyde-align/tree/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study):

```sh
python experiments/answer-provenance/export.py path/to/runs/ice-9dc173e/decision-study --output runs/provenance-inputs
```

## Figure 5 in the final report

The grouped bars use the **3B reader with Jev**. Join the [answer traces](answers.jsonl) to the [Table 1 per-question results](../retrieval-comparison/per_question.jsonl) by dataset and question ID. The grouping variable is complete **selected** evidence. The `complete_support` field in the answer traces describes the evidence actually **cited** and answers a different question.

Run this Python from the repository root in the [final plotting environment](../../results/final/README.md#reproduce-the-results) to reproduce the counts and draw the two panels.

```python
import json
from pathlib import Path
import matplotlib.pyplot as plt

def records(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines()]

coverage = {(r["dataset"], r["question_id"]): r["jev"]["complete"]
            for r in records("experiments/retrieval-comparison/per_question.jsonl")}
answers = records("experiments/answer-provenance/answers.jsonl")
labels = ["All questions", "Answered", "Source-linked", "Exact answer"]
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharex=True, layout="constrained")
for ax, dataset, title in zip(axes, ["musique", "qasper"], ["MuSiQue", "QASPER"]):
    for complete, offset, name in [(1, -0.18, "Complete"), (0, 0.18, "Incomplete")]:
        group = [r for r in answers if r["dataset"] == dataset and r["reader"] == "3B"
                 and r["selector"] == "jev" and coverage[dataset, r["question_id"]] == complete]
        counts = [len(group), sum(r["status"] == "answered" for r in group),
                  sum(bool(r["source_linked_answer"]) for r in group),
                  sum(r["exact_match"] for r in group)]
        print(dataset, name, counts)
        bars = ax.barh([i + offset for i in range(4)], counts, 0.32, label=name)
        ax.bar_label(bars, padding=2)
    ax.set(yticks=range(4), yticklabels=labels, xlim=(0, 40), xlabel="Questions", title=title)
    ax.invert_yaxis()
axes[1].legend(title="Selected evidence", fontsize=8)
output = Path("runs/figure-5.pdf")
output.parent.mkdir(exist_ok=True)
fig.savefig(output)
```
