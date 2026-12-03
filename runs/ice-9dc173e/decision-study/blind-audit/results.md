# Blinded audit of recovered evidence

We audited every held-out ordinary MiniLM question for which GPT selection newly retrieved a complete annotated evidence set: 12 MuSiQue and 8 QASPER questions. Two AI reviewers independently graded all 40 Gemma responses. Each saw the question, accepted references, prediction and its five source paragraphs. Opaque IDs hid the selection method, automatic scores and annotated evidence labels. No outside facts were used to credit missing links.

Both reviewers agreed on all 40 correctness labels and 39 of 40 support labels. A third blinded AI reviewer adjudicated the remaining support label. Correctness requires the requested answer to agree substantively with a reference; full support requires the paragraphs to justify the central answer end to end.

| Dataset | Selection | Correct | Partial | Incorrect | Abstained | Fully supported | Both correct and fully supported | Exact matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| musique | First five | 2 | 1 | 5 | 4 | 1 | 1 | 0 |
| musique | GPT-selected five | 7 | 2 | 2 | 1 | 4 | 4 | 0 |
| qasper | First five | 3 | 2 | 1 | 2 | 4 | 2 | 2 |
| qasper | GPT-selected five | 4 | 3 | 1 | 0 | 5 | 3 | 2 |

On 7 questions, GPT selection changed the answer from abstaining, incorrect or partial to substantively correct. On 1 question it changed a correct answer to an incorrect one. The remaining 12 kept their prior correctness status.

Exact match credited two answers in each arm. Nine selected-arm answers were graded substantively correct despite missing exact match. These counts apply only to the 20 questions selected for evidence recovery. They do not estimate semantic accuracy across all 120 questions. Independent AI reviewers can share model biases; no human adjudication was performed.

[First review](reviewer_a.jsonl) · [Second review](reviewer_b.jsonl) · [Blind adjudication](adjudication.jsonl) · [Question-level results](unblinded.jsonl)
