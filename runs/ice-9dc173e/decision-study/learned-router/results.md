# Can a learned policy spend the retry budget better?

The fixed dense-abstention rule scored higher than the learned router at the published retry budgets on both frozen training samples. On QASPER, the learned router spent two retries on existing answers. Both scored the same after retry. The two abstentions it skipped would have recovered one exact match and one partial answer. MuSiQue showed a smaller difference. Six retries moved to existing answers, and the net change was less than one tenth of an F1 point.

| Dataset | Retries per 100 | Learned F1 | Abstention first | Malformed first | Abstention then low coverage | Uniform random, expected | Learned minus abstention first, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MuSiQue, primary | 42 | 16.10 | 16.19 | 16.19 | 16.19 | 14.08 | −0.08 [−0.32, +0.14] |
| QASPER, primary | 12 | 37.78 | 38.87 | 38.87 | 38.87 | 34.05 | −1.09 [−3.21, 0.00] |
| MuSiQue | 10 | 14.90 | 13.25 | 14.98 | 12.89 | 12.99 | +1.66 [−0.92, +4.96] |
| QASPER | 10 | 36.45 | 38.54 | 38.54 | 37.66 | 33.83 | −2.09 [−5.18, 0.00] |

F1 and differences are on a 0–100 scale and rounded independently. The published budgets cover every dense abstention, so all three abstention-prioritizing rules make identical decisions there. The ten-retry rules can choose different questions. On MuSiQue at ten retries, the learned router beat the hash tie-break used by abstention-first, but its interval spans zero and prioritizing malformed responses scored 0.08 points higher. Neither primary comparison met the [protocol's criterion](protocol.md) for advancing the learned router.

At the primary budgets, learned routing returned 17 HyDE answers on MuSiQue and 11 on QASPER. Some replaced existing answers. Final abstentions were 30 and 3, compared with 27 and 1 under the fixed rule. Exact match was 9% and 20% for learned routing, compared with 9% and 21% for the fixed rule. Each policy would use 142 and 112 reader calls at those budgets, or 268 and 148 total generative calls with three uncached HyDE passage generations per retry. The replay made zero new calls. The [machine-readable results](summary.json) include exact unrounded metrics and the expected outcomes of random selection.

## What the model learned

Each dataset has its own ridge regression with nine first-pass inputs and a fixed penalty of 20. Each fold's model predicts the signed F1 gain from switching to a non-abstaining raw HyDE answer, keeping dense if HyDE abstains. With 80 fitting rows per fold, MuSiQue presents a sparse target. Across its 100 questions, 20 retries could improve F1, 8 could lower it and 72 would tie. The QASPER counts are 32 improvements, 21 losses and 47 ties.

The two largest absolute coefficients in the fit to all 100 MuSiQue rows are malformed JSON (+0.064 F1 per training standard deviation) and cited evidence coverage of the dense prediction (−0.029). For QASPER they are dense abstention (+0.086) and cited evidence coverage (−0.060). These coefficients describe associations among correlated features. The table above uses only out-of-fold predictions. Each fold's intercept, weights, means and scales, and each final fit are available in [models.json](models.json).

## Grouping and uncertainty

Each of the five test folds contains 20 questions. QASPER has 95 distinct papers, including four appearing more than once. MuSiQue contains 24 repeated numeric subquestion identifiers across question IDs. Connecting all rows that share an identifier produces 86 components, the largest with four questions. All rows of each paper or component stay in one fold. MuSiQue grouping does not capture differently identified paraphrases or shared Wikipedia pages. The code uses group keys and question IDs only for fold assignment and deterministic tie-breaking.

We rank each fold separately and require equal budgets across policies inside that fold. The primary quotas follow the observed dense abstentions. Uniform random gives each question its fold's retry probability and reports the exact expected score. This experiment estimates performance for batches with fixed retry quotas. An online policy would need a threshold.

The intervals resample 86 MuSiQue components or 95 QASPER papers, with replacement, 10,000 times. Each draw preserves the paired policy outcomes and weights questions equally within the resampled cohort. The intervals condition on the fitted fold models, fold assignment and archived completions. They exclude training-set refit variability and generation variability. Each dataset contributes one frozen sample of 100 training questions. These measurements do not establish performance on a held-out split.

Run `python -B runs/ice-9dc173e/decision-study/learned-router/router.py` from the repository root with NumPy installed. The script checks question identities, rescoring against the pinned answer implementation, fold disjointness, equal budgets, and exact reproduction of the archived abstention rule. The [decision log](decisions.jsonl) includes each question's first-pass features, held-out score prediction, actions and downstream outcomes.
