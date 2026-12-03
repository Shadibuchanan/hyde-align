# Half-rotation of blinded paragraph order

Status is complete. Completed 32 of 32 rotated decisions and 0 missing original-order counterparts. The paired analysis covers 32 questions in four-stratum rounds with receipts under both orders. The sealed archive retains its own denominator.

After rotation, Qwen retained 145 of 160 numeric label slots and 17 of 160 original paragraph slots. Both orders selected labels 1 through 5 on 24 questions. On those questions the two selected paragraph sets are disjoint by construction. Complete support appeared on 5 questions before rotation and 6 after.

| Cohort / dataset | N | Paragraph overlap / 5 | Label overlap / 5 | Both chose labels 1–5 | Qwen complete, original / rotated | First displayed complete, original / rotated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| confirmation/musique | 8 | 1.12 | 3.88 | 4 | 1 / 1 | 1 / 0 |
| confirmation/qasper | 8 | 0.00 | 5.00 | 8 | 1 / 2 | 1 / 2 |
| dev/musique | 8 | 1.00 | 4.25 | 4 | 0 / 0 | 0 / 0 |
| dev/qasper | 8 | 0.00 | 5.00 | 8 | 3 / 3 | 3 / 3 |

Paragraph overlap compares actual paragraph identities. Label overlap compares numeric labels after relabeling. Each reported row uses identical questions for both orders. [Paired raw identities and evidence](rotation-per-question.jsonl) and [frozen protocol](protocol.md).
