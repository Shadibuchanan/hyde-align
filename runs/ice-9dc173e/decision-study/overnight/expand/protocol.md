# Can Jev decide when to search the rest of the document?

This follow-up was specified after counting eight repairable five-paragraph omissions and 101 missing-ten questions, before scoring any outside paragraph. It is exploratory. Keep the original 60 questions in each dataset and cohort, including every negative outcome.

* Reuse the frozen median-entropy gate. For flagged questions rerank all candidate paragraphs in the original MuSiQue bundle or QASPER paper with the same pinned cross-encoder. Return its five best. Keep Jev's original five elsewhere.
* Report Jev alone, full reranking on every question, and random widening at the same dataset/cohort-specific rate. Average the two potential outcomes analytically for the random control. Show actual pair counts for inference cost, since longer QASPER papers can make an equal intervention rate more expensive.
* As a secondary policy keep the three Jev-selected paragraphs with highest reported marginal inclusion (ties by original rank), then fill the remaining two slots with the cross-encoder's highest-ranked paragraphs from the whole bundle, including other Jev paragraphs. Apply the same gate and random-control analysis.
* Score complete annotated evidence with at least one annotated set contained in the five. Count absolute improvements and harms; use the saved connected-component/paper groups for paired bootstrap intervals. None of these evidence scores is an answer-quality measurement.
