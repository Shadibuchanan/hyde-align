# Display-order control and rotated prompts

[The matched control](results.md) compares Qwen and previously observed Jev selections to the same question's first five displayed passages. The [rotation report](rotation-results.md) compares repeated numeric labels with repeated original paragraph IDs after a five-position shift. Read the [protocol](protocol.md) for the sampling rule and priority order.

`python -B design.py` verifies the 32 prespecified question and request identities against the frozen artifacts. `python -B score.py` recomputes the no-inference control from existing archived and fresh Qwen receipts. `python -B rotation.py` refreshes the control while earlier studies run and resumes the 32-request checkpoint only after the reader-size experiment finishes and its server exits. `python -B supervise.py` keeps a separate bounded supervisor for unexpected worker exits. Each process has its own exclusive lock.

[Current phase](progress.json), [raw-request hashes and paragraph mappings](tasks.jsonl), [matched evidence summary](control-summary.json), and [paired rotation summary](rotation-summary.json).
