# Did a hop instruction help Qwen answer MuSiQue questions?

The analysis covers 60 of 60 planned confirmation questions with all four answers. The supplemental stage has 117 of 117 distinct new Qwen completions. Its status is `complete`.

The comparison crosses Jev or cross-encoder selection of five passages with the original reader prompt or the added instruction to use and cite each supporting step. The same local Qwen 2.5 1.5B reader produces all four answers. The original arms come from the core Qwen checkpoint.

| Policy | Mean F1 | Complete citations | Abstentions | Exact answers | Mean cited paragraphs | Mean prompt / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jev_map | 27.39% | 4/60 | 6/60 | 12/60 | 1.00 | 770.9 / 68.0 |
| jev_map_hop | 27.61% | 5/60 | 2/60 | 11/60 | 1.43 | 787.9 / 70.1 |
| cross_encoder | 20.48% | 0/60 | 7/60 | 8/60 | 1.05 | 760.9 / 76.0 |
| cross_encoder_hop | 13.18% | 3/60 | 7/60 | 4/60 | 1.45 | 777.9 / 89.2 |

| Hop instruction minus vanilla | F1 change, points (95% CI) | Complete citation change, points (95% CI) | Abstention change, points (95% CI) |
| --- | ---: | ---: | ---: |
| average | -3.55 (-8.53, +1.32) | +3.33 (-1.92, +9.68) | -3.33 (-9.17, +1.79) |
| jev_map | +0.21 (-4.91, +5.56) | +1.67 (-5.36, +8.93) | -6.67 (-13.79, -1.56) |
| cross_encoder | -7.30 (-15.05, -0.68) | +5.00 (+0.00, +11.11) | +0.00 (-7.94, +8.20) |
| interaction | +7.52 (-0.14, +15.63) | -3.33 (-8.62, +0.00) | -6.67 (-16.39, +1.75) |

The primary effect averages the two within-selector F1 changes on each question. The interaction subtracts the cross-encoder instruction effect from the Jev instruction effect. Nominal intervals resample question components, preserving all four responses within each question.

The instruction increased citation completeness and reduced F1 on 0/60 jev_map questions, 0/60 cross_encoder questions.

[Frozen protocol](protocol.md) · [Question-level predictions and scores](per_question.jsonl) · [Paired contrasts and tradeoffs](summary.json)
