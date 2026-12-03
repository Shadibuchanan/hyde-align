# Held-out MiniLM answers after evidence selection

The two arms use five source paragraphs from the same ten MiniLM retrieved. Gemma receives the same question and dataset-specific answer instruction. The GPT-selected arm keeps the original retrieval order.

| Dataset | Questions | First-five F1 | Selected-five F1 | Paired change, 95% interval | F1 gains / losses / ties | Exact matches, first → selected |
| --- | ---: | ---: | ---: | --- | --- | --- |
| MuSiQue | 60 | 7.97 | 9.78 | +1.81 [-1.06, +4.57] | 16 / 8 / 36 | 1 → 1 |
| QASPER | 60 | 39.36 | 38.01 | -1.35 [-6.55, +4.01] | 8 / 14 / 38 | 13 → 13 |

The secondary answer check used 60 frozen development questions per dataset. Each interval uses 10,000 paired bootstrap draws over 46 MuSiQue subquestion groups or 54 QASPER papers. Intervals condition on the frozen selectors and single reader completions. The endpoints were fixed before evaluating this development slice. [Protocol](../validation/protocol.md)

PACE ICE job 7431973 produced 228 distinct Gemma completions for 240 arm outcomes. Identical prompts within a question shared one completion. The local scorer reconstructed every prompt, verified source hashes, and reproduced the remote summary. [Scores](7431973/summary.json) · [Question outcomes](7431973/per_question.jsonl) · [Raw completions](7431973/responses.jsonl)
