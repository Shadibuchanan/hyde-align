# Local Qwen evidence selector

This conditional experiment gives the Qwen2.5-1.5B-Instruct CPU model Jev's evidence selection problem. All 240 reconstructed requests reproduce the original Jev submission hashes. Qwen receives the same instructions and blinded paragraph data. Its JSON decoder can choose one of the same 252 sets of five. Qwen's model, chat formatting, and decoding differ from Jev's.

The worker waits for the core Qwen reader, supplementary citation experiment, and all-ten reader requests to finish. It verifies 117 unique supplementary completions and the completed reader status for 927 original and all-ten completions. The reader records that status after stopping its own server. The selector reuses the same model and binary files in a new single-slot CPU server. No downloads or external inference occur.

Run `python -B design.py` to check the frozen requests. Run `python -B run.py` to resume the local queue using existing checkpoints. `progress.json` records the current phase. `summary.json` scores completed four-question rounds, with one question per dataset and cohort. `per_question.jsonl` records decisions, comparisons and token counts. `checkpoint.sqlite3` retains every raw local completion. All workers stop at 2026-12-01 16:04 UTC. [Prespecified measures](protocol.md) and [input hashes](frozen.json).
