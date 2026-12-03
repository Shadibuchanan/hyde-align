# Retry after a dense-reader abstention

On the frozen training samples, running raw HyDE after Gemma abstained on the dense results raised answer token F1 on both datasets. The fallback took 54 second attempts across 200 questions and returned 26 additional answers. Twenty had positive token overlap with a reference. The experiment replayed existing outputs and made zero model calls.

| Training sample | Method | Token F1 | Exact match | Abstentions | Answer calls | Total uncached generative calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue, 100 | BM25 | 6.88% | 3% | 48 | 100 | 100 |
| | Dense | 12.71% | 9% | 42 | 100 | 100 |
| | Raw HyDE | 12.94% | 6% | 43 | 100 | 400 |
| | Dense with fallback | 16.19% | 9% | 27 | 142 | 268 |
| Qasper, 100 | BM25 | 32.44% | 18% | 6 | 100 | 100 |
| | Dense | 33.22% | 19% | 12 | 100 | 100 |
| | Raw HyDE | 35.41% | 17% | 11 | 100 | 400 |
| | Dense with fallback | 38.87% | 21% | 1 | 112 | 148 |

The fixed rule keeps every dense answer. If the dense reader returns invalid JSON or sets `insufficient` to true, the rule tries raw HyDE. It returns that answer if available and otherwise abstains. The cold-cache budget counts three passage generations each time HyDE runs. Embedding and retrieval work are outside these counts. The experiment used one archived Gemma response per method and question.

Across both samples, the cold-cache calculation yields 416 generative calls for the fallback, 800 for always using raw HyDE, and 200 for dense alone. With HyDE passages already cached, the counts become 254, 200, and 200. Partial caching saves calls against always using raw HyDE only when the passage requests skipped on questions answered by dense exceed the 54 added answer calls. The original generator issued three parallel requests per question. A service that batches three passages into one request would count 308 fallback requests and 400 always-HyDE requests with a cold cache. These are request counts. The replay did not measure token cost or latency, and it excludes tokenizer API calls and encoder work.

| Dataset | Comparator | F1 gains / losses / ties | EM gains / losses / ties |
| --- | --- | ---: | ---: |
| MuSiQue | BM25 | 32 / 10 / 58 | 7 / 1 / 92 |
| | Dense | 10 / 0 / 90 | 1 / 1 / 98 |
| | Raw HyDE | 16 / 10 / 74 | 3 / 0 / 97 |
| Qasper | BM25 | 27 / 27 / 46 | 3 / 0 / 97 |
| | Dense | 10 / 0 / 90 | 2 / 0 / 98 |
| | Raw HyDE | 28 / 22 / 50 | 4 / 0 / 96 |

F1 can only hold or increase against dense under this rule because the replaced dense abstentions all score zero F1. One MuSiQue row illustrates a quirk of the canonical exact-match scorer. On `2hop__107159_80243`, the reference alias `$` normalizes to an empty string, so dense's abstention earns exact match. The HyDE response contains “Hong Kong dollar” within a full sentence and earns zero exact match.

We also rescored all 200 questions after removing reference aliases that normalize to empty. One alias on one MuSiQue question was affected. Every question retained at least one reference. Only dense MuSiQue EM changed, from 9% to 8%. The table gives sensitivity token F1 / EM. The first table uses the official scorer.

| Training sample | BM25 | Dense | Raw HyDE | Dense with fallback |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue | 6.88% / 3% | 12.71% / 8% | 12.94% / 6% | 16.19% / 9% |
| Qasper | 32.44% / 18% | 33.22% / 19% | 35.41% / 17% | 38.87% / 21% |

| Dataset | Dense failure that triggered retry | Attempts | HyDE answered | Positive F1 | Contribution to dataset F1 gain |
| --- | --- | ---: | ---: | ---: | ---: |
| MuSiQue | Invalid JSON | 6 | 4 | 4 | +2.20 points |
| | Valid JSON, insufficient evidence | 36 | 11 | 6 | +1.29 points |
| Qasper | Invalid JSON | 9 | 9 | 8 | +4.31 points |
| | Valid JSON, insufficient evidence | 3 | 2 | 2 | +1.33 points |

The paired result favors testing an answer-stage retry on held-out questions. Most of the F1 gain came after a JSON failure. A same-context format-repair control would help distinguish that benefit from changing retrievers.

## Deterministic format repair

The same reference-free decoder ran on both datasets. After a JSON parse failure, it tries to unwrap one complete JSON object from prose or Markdown fences, rejects ambiguous surrounding JSON syntax, and validates the result against the pinned answer schema. The schema requires an answer string, a citations array of strings, and an insufficient-evidence boolean. The decoder can neither insert missing fields nor complete a truncated response.

| Malformed dense output | MuSiQue | Qasper |
| --- | ---: | ---: |
| Empty output | 0 | 0 |
| Complete schema-valid object inside a wrapper | 0 | 0 |
| Normal stop, unterminated answer string ending in a typographic quote | 6 | 6 |
| 256-token limit reached inside answer string | 0 | 2 |
| 256-token limit reached inside repeating citation array | 0 | 1 |

All 15 lacked the required `insufficient` field. Fourteen also lacked the `citations` field. None could be recovered with this rule. Several carried readable answer text, including “Hong Kong dollar” in the malformed dense response discussed above. Using the text alone would require deciding whether the model had sufficient evidence.

| Training sample | Policy | Token F1 | Exact match | Abstentions | HyDE retries |
| --- | --- | ---: | ---: | ---: | ---: |
| MuSiQue | Original dense | 12.71% | 9% | 42 | 0 |
| | Dense with format repair | 12.71% | 9% | 42 | 0 |
| | Original fallback | 16.19% | 9% | 27 | 42 |
| | Format repair followed by HyDE fallback | 16.19% | 9% | 27 | 42 |
| Qasper | Original dense | 33.22% | 19% | 12 | 0 |
| | Dense with format repair | 33.22% | 19% | 12 | 0 |
| | Original fallback | 38.87% | 21% | 1 | 12 |
| | Format repair followed by HyDE fallback | 38.87% | 21% | 1 | 12 |

No question changed its score or route. These results rule out wrapper removal as an explanation for the fallback's gain on these samples. A fresh reader response on the original dense context remains a separate experimental control.

Run `python runs/ice-9dc173e/creative/fallback/format_control.py` after the main replay. It writes `format_summary.json`, the 15 malformed outputs with parser diagnostics in `format_invalid_rows.jsonl`, and 200 paired decisions in `format_comparison.jsonl`.

An unattainable oracle that uses the references to choose whichever dense or raw HyDE response scores higher reaches 17.70% F1 and 10% EM on MuSiQue and 44.56% F1 and 21% EM on Qasper. Including BM25 raises those ceilings to 19.61% F1 and 11% EM, and 46.85% F1 and 21% EM, respectively. Each ceiling maximizes its own metric separately.

Run `python runs/ice-9dc173e/creative/fallback/replay.py` from the repository root. The replay checks all 600 stored responses with the pinned scorer, requires exact question-ID coverage and shared references, and checks standalone totals against the previously verified results. The output includes the per-question choices and input hashes. The original answer folders came from `pace-ice:scratch/hyde-align/milestone-9dc173e/runs/{musique,qasper}-answers`. Each adjacent `retrieval_config.json` came from the corresponding `{dataset}-comparison-7417094/config.json`.
