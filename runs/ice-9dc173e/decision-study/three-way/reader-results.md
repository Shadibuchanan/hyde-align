# Held-out reader comparison with Jev

Each selector supplied five paragraphs from the same frozen MiniLM top ten. Gemma read the paragraphs in retrieval order using the original dataset-specific answer prompt.

| Dataset | Five-paragraph source | Answer F1 | Exact matches / 60 | Abstentions / 60 | Complete evidence / 60 |
| --- | --- | ---: | ---: | ---: | ---: |
| MuSiQue | MiniLM first five | 7.97 | 1 | 26 | 11 |
| MuSiQue | GPT-4.1 mini | 9.78 | 1 | 19 | 23 |
| MuSiQue | Jev 1.14.0 | 11.24 | 1 | 18 | 28 |
| QASPER | MiniLM first five | 39.36 | 13 | 8 | 26 |
| QASPER | GPT-4.1 mini | 38.01 | 13 | 4 | 33 |
| QASPER | Jev 1.14.0 | 42.20 | 12 | 8 | 33 |

| Dataset | Jev compared with | Paired F1 change, points | 95% interval | F1 gains / losses / ties |
| --- | --- | ---: | --- | --- |
| MuSiQue | MiniLM first five | +3.27 | [+1.00, +5.84] | 17 / 8 / 35 |
| MuSiQue | GPT-4.1 mini | +1.46 | [-1.30, +4.59] | 12 / 14 / 34 |
| QASPER | MiniLM first five | +2.84 | [-2.36, +7.58] | 16 / 8 / 36 |
| QASPER | GPT-4.1 mini | +4.20 | [-1.77, +9.94] | 15 / 6 / 39 |

Intervals use 10,000 paired bootstrap draws, grouped by 46 MuSiQue subquestion components or 54 QASPER papers. They condition on this development slice and a single answer per unique prompt.

PACE ICE job 7436622 generated 102 new Gemma responses. The remaining 18 Jev prompts exactly matched archived prompts. Local verification reconstructed all 360 arm prompts and scores from the frozen sources and complete reader outputs. [Scores](7436622/summary.json) · [Per-question answers](7436622/per_question.jsonl) · [New completions](7436622/new_completions.jsonl)
