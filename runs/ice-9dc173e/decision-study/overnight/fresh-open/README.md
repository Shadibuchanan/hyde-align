# Fresh open decision selector

This experiment tests a fixed Qwen 2.5 1.5B selector on questions from previously unused papers and MuSiQue subquestion components. Its primary comparison is against BGE at the same five-passage reader budget. Evidence selection and answer generation have separate outcomes. The conditional answer experiment compares the same Qwen reader using evidence from Qwen, BGE or a development-trained frozen student.

- [Evidence results](results.md) and [question-level scores](evidence-per-question.jsonl).
- [Three-arm reader results](reader-results.md) and [reader protocol](reader-protocol.md).
- [Question and analysis freeze](protocol.md), [final IDs](frozen.json), [independent exclusion audit](audit.json), and [frozen blinded request identities](requests-frozen.json).
- [Retrieval validation](retrieval-validation.json), [retrieval artifact hashes](retrieval-provenance.json), and [runtime status](progress.json).

## Cohorts and source pools

The fresh sample contains 47 MuSiQue questions (20 two-hop, 20 three-hop, seven four-hop) and 60 QASPER papers. Only seven four-hop questions survived the prior-group exclusions. One selected QASPER paper provides seven paragraphs; the MiniLM and BGE rerankers score all its available candidates. The fixed open action space of five out of ten applies to 47 MuSiQue and 59 QASPER questions. Any three-way answer comparison uses that same group of 106 questions.

The local retriever uses the pinned repository's original wordpiece windows, pooling across windows and exact cosine scoring. The ONNX adapter replaces the transformer forward pass only. The 12-question verification checks all ten ranked source IDs and their text against both previous exports. Inputs retain original paragraph IDs and retrieval order. The selection server receives a question and ten shuffled, numbered passages, with no answer, original rank or gold annotation.

## Reproduce on this workspace

Run `cohort.py` with Python 3.12 or later from this directory. It verifies both archived freezes and the pinned Git objects. The initial direct-exclusion audit is retained separately. The final freeze uses transitive components across all 500 manifest IDs. Rebuilding either input file requires the two pinned raw sources in `../../validation`.

```powershell
$onnx = '..\rerank\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
python -B cohort.py
& $onnx -B retrieve.py
python -B audit.py
& $onnx -B rank.py minilm
& $onnx -B rank.py bge
python -B analysis.py
python -B verify_answers.py
```

The fresh BGE job waits for the original BGE run's validated summary. Each reranker writes an SQLite checkpoint per question and publishes its scored JSONL only after completing the full cohort. The student application reads the MiniLM logits in the parent study and produces `../student/fresh-selections.jsonl`.

`pipeline.py` is the single serial worker for this lane. It waits for the earlier Qwen reader and selector to finish, verifies their frozen Qwen files, then collects fresh selection receipts. The conditional three-arm reader stage starts after fresh selection, BGE and student outputs are complete. The worker saves each physical Qwen response immediately and reuses identical prompts within its reader stage. The original UTC study cutoff also bounds this worker. The existing process publishes its PID, current phase and cutoff in `progress.json`. `analysis.py` can independently rescore completed evidence decisions from raw receipts at any time.

`supervise.py` monitors these three local processes through the fixed deadline. A single lock protects the supervisor and another protects the Qwen pipeline. Recovery matches the exact script path and the reranker argument. Orphan cleanup checks the previous worker's process identity together with the exact llama-server binary directory and pinned model path. The supervisor attempts up to three recoveries per worker. It runs `audit.py`, `analysis.py` and `replay.py` at normal completion or the cutoff. [Recovery state](supervisor-state.json) · [Recovery decisions](supervisor-events.jsonl)
