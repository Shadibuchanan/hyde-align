# Rating experiment verification

The worker committed 64 raw responses and closed its server at 15:38 UTC on December 1, 2026. The process inventory showed zero live llama-server processes after completion. The admission receipt records replay of all 42 preceding suffix questions across their 126 answer arms, using 124 distinct reader receipts.

Running `python -B verify.py` independently reconstructed each rating, enumerated all 252 five-paragraph subsets per response, and checked the primary and alternate tie breaks against those optima. It reproduced each question's complete-evidence score, recall, uniform-over-ties expectation, paired endpoint totals, paragraph overlap and numeric-label overlap for all 32 questions. Eight complete balanced rounds were available.

| Artifact | SHA-256 |
| --- | --- |
| frozen.json | `03b477acfc91f6d021f17cfcd8a650f639608914c33c0c611ca69075a9740281` |
| checkpoint.sqlite3 | `6a9c5c22ae14afff3dd8016a4b6bff6abec337248229c5fd9b34319dedbb8c9b` |
| summary.json | `450e3c69d2718e7e191f20c99440d1755a9272ffe3d189391dd21467e101d7de` |
| per-question.jsonl | `f32d1addf19f1a2952d3350698e519860d52095335c302bd0534ad8f2fac1e62` |
