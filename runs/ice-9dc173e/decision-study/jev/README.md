# Jev evidence selection on the frozen 120 questions

The comparison uses the same 60 MuSiQue and 60 QASPER development questions, ten MiniLM candidates, and five-paragraph reader budget as the archived GPT-4.1 mini experiment. The first-five and GPT arms reuse their saved decisions. Each Jev request uses the archived GPT user message verbatim as its state, including the complete text, titles, and blinded paragraph labels. The request contains no retrieval scores, reference answers, or evidence annotations. [Original validation protocol](../validation/protocol.md)

Jev receives the same selection instructions as GPT. GPT generated five labels. Jev 1.14.0 instead chooses one of the 252 combinations of five labels, listed in numeric lexicographic order and named with space-separated labels. This single Choice preserves the joint evidence decision. Jev outputs a choice, confidence and probabilities. Only its choice determines the selected set. A response from the pinned model with valid usage and a missing or invalid choice retains the retriever's first five. Provider failures interrupt the run. [TypeSafe Choice](https://docs.typesafe.ai/primitives/choice) · [API schema](https://api.typesafe.ai/openapi.json)

All 120 request bodies were frozen before calling Jev. The preflight verifies each saved GPT prompt hash, model, and display order and checks a combined SHA-256 digest of the Jev requests. The largest full request is 16,065 UTF-8 bytes, and all paragraphs are intact. Jev accepts 255 options and has default limits of 32k tokens per question and 64k per request. The byte count provides a size check. The API reports the actual input token count; a context-limit error stops the run. [TypeSafe model limits](https://docs.typesafe.ai/models)

## Run

Use the repository root and run the provider step on one machine. The two hosts would otherwise have independent checkpoints. The selector and preflight use Python's standard library. The scorer and tests use the project's NumPy installation.

PowerShell on the local checkout, with the authorized project's `TYPESAFE_API_KEY` available to the process:

```powershell
$jev = 'runs/ice-9dc173e/decision-study/jev'
python "$jev/selector.py" preflight
python "$jev/test_selector.py"
python "$jev/selector.py" run
python "$jev/selector.py" score
```

On ICE, run from the checkout that contains the frozen validation exports and this directory. Use the project's existing Python environment with NumPy and the authorized key in the job environment:

```bash
module load python/3.11.9
source .dense/bin/activate
jev=runs/ice-9dc173e/decision-study/jev
python "$jev/selector.py" preflight
python "$jev/test_selector.py"
python "$jev/selector.py" run
python "$jev/selector.py" score
```

The `run` command checkpoints each raw response in `heldout/receipts.sqlite3` before validating it. With `run --limit 1`, only the first frozen question is processed. Rerun the full command to resume. Concurrent calls sharing this database serialize. A network failure or interruption after the provider processes a request and before the response is saved can leave one call outside the recorded costs.

`score` requires all 120 real receipts in the chosen output directory. It writes `heldout/decisions.jsonl` for the reader, `heldout/per_question.jsonl` for paired analysis, and `heldout/summary.json`. Per-dataset summaries include complete evidence at five, best alternative-gold-set recall, top-ten coverage, paired gains and losses, and nominal 95% percentile intervals using 20,000 paired cluster resamples. Clusters follow the original protocol. The tests use temporary offline fixtures to check that the controls reproduce the archived summaries and that resume skips saved requests.

Selector costs apply published rates to the saved responses. TypeSafe charges $0.042 per million input tokens and zero for output. GPT-4.1 mini rates are $0.40 per million uncached input tokens, $0.10 for cached input, and $1.60 for output. Baseline selection incurs zero incremental model cost. Reader inference and retrieval have separate costs. [TypeSafe pricing](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost) · [OpenAI model pricing](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
