# Fresh confirmation

Run from the repository root. The frozen policy selects five of the same ten MiniLM candidates seen by the first-five control. Both arms send five paragraphs to the pinned Gemma reader in original retrieval order. Identical reader prompts for a question share one generation.

## Before drawing fresh questions

The policy freeze records the model ID, request and fallback implementation, reader prompts and configurations, canonical scorer digest, and hashes of execution code. Execute it once after choosing the policy on the completed prior comparison. Pass `gpt` or `jev` according to that decision. The freeze command operates independently of fresh input files.

```powershell
$c = 'runs/ice-9dc173e/decision-study/confirmation'
python "$c/test_confirmation.py"
python "$c/policy.py" freeze --model jev
```

## After verification of the fresh slice

The selector checks each export against the transfer receipt from the independent full-source replay, then verifies model, data and request identities. Run on the machine that has the authorized provider key. The checkpoint recovers completed requests on subsequent runs.

```powershell
python "$c/policy.py" select
python "$c/answers.py" preflight
```

On ICE, use the same checkout, verified exports and confirmation scripts. For a selector run elsewhere, copy `results/policy.json`, `results/input_hashes.json` and `results/decisions.jsonl` from that run, preserving their bytes. Keep the selector's SQLite receipt archive with the experiment.

```bash
c=runs/ice-9dc173e/decision-study/confirmation
sbatch "$c/reader.sbatch"
```

The launcher checks selection provenance, starts the pinned local vLLM server, checkpoints responses under `results/reader/`, and scores all 120 pairs. Rerunning the job uses saved responses. For an offline replay with NumPy available, run `python "$c/answers.py" score`. The summary reports complete evidence, recall, answer F1, exact match, abstentions, paired changes and selector cost. The per-question file records predictions, selected IDs and prompt hashes for both arms. Both the reported cohort means and the bootstrap resamples use all confirmed questions in each dataset. Evidence intervals use the original 20,000 group resamples; answer intervals use the original 10,000. The selector cost estimate uses the recorded provider token counts and the rates fixed in the policy's hashed calculation code.
