# Conditional two-reader comparison

This experiment evaluates the same five passages from Jev and BGE under two Qwen2.5 reader sizes on the existing confirmation questions. The operator froze the endpoints and schedule before reviewing per-question reader outcomes. Earlier evidence-selection experiments informed the question. [Protocol](protocol.md) · [Official 3B checkpoint](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe)

The worker waits for the original reader, hop-reader supplement, local selector and final fresh-open reader to complete and for their servers to exit. It reuses verified 1.5B prompt matches, runs 3B requests locally and checkpoints model-specific raw receipts in SQLite. A Windows job object ties each server to the worker's lifetime. A timer ends the active reader server by 16:04 UTC on December 1, 2026. The supervisor restarts an unexpectedly exited worker. `progress.json` records the current gate or request.

The frozen manifest has 240 selector outcomes and 234 distinct prompts per model. Six questions have identical five-paragraph sets under Jev and BGE. The original 1.5B manifest contains 145 exact prompt matches, including all 120 Jev selections. A full run therefore requires 89 new 1.5B responses and 234 new 3B responses. [Frozen prompt identities](tasks.jsonl) · [Configuration and hashes](frozen.json)

In PowerShell, run from this directory with the study's Python environment and the existing second-reader llama.cpp bundle.

```powershell
python -B assets.py
python -B verify.py
.\start.ps1
```

Once a checkpoint exists, `python -B replicate.py --report` replays the raw receipts without inference. The final report and its denominators are saved to `results.md` and `summary.json`. The comparison can report a partial result when the preceding jobs use most of the allotted time.
