# Reader size and evidence selection

The run is complete. It contains 468 distinct model-and-prompt receipts and 480 of 480 planned arm outcomes. Each dataset contains 60 questions.

| Dataset | Reader | Complete paired questions | Jev F1 | BGE F1 | Jev minus BGE in points [95% interval] |
| --- | --- | ---: | ---: | ---: | --- |
| musique | 3B | 60/60 | 9.7 | 2.8 | +6.8 [+2.0, +12.5] |
| musique | 1.5B | 60/60 | 27.4 | 20.3 | +7.1 [-3.3, +18.0] |
| qasper | 3B | 60/60 | 17.4 | 17.2 | +0.2 [-5.4, +6.2] |
| qasper | 1.5B | 60/60 | 31.4 | 31.4 | -0.1 [-1.8, +2.0] |

The interaction is the within-question change in the Jev-minus-BGE effect when moving from 1.5B to 3B.
musique contributed 60/60 paired questions, with a change of -0.3 F1 points [-13.0, +12.9].
qasper contributed 60/60 paired questions, with a change of +0.2 F1 points [-5.6, +6.4].

Intervals use paired cluster resampling with the study's existing groups. Five-rank scheduling blocks alternate readers. Each reported rank has both selectors for one question from each dataset. [Protocol](protocol.md) · [Denominators and metrics](summary.json) · [Per-question outcomes](per_question.jsonl)
