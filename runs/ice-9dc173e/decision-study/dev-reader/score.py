"""Rebuild every development prompt, score its response and bootstrap paired differences."""
import json
from pathlib import Path
import sys

import numpy as np

from reader import ARMS, DATASETS, HERE, TRAIN, ac, prepare


def bootstrap(cohort):
    groups = sorted({r["group"] for r in cohort})
    rng = np.random.default_rng(20261130)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    indices = {g:i for i,g in enumerate(groups)}
    weights = draws[:, [indices[r["group"]] for r in cohort]].astype(float)
    return weights / weights.sum(axis=1)[:, None]


def score(folder):
    tasks, configs, hashes, examples = prepare()
    provenance = json.loads((folder / "provenance.json").read_bytes())
    assert hashes == provenance["input_sha256"] and configs == provenance["reader_configs"]
    code, _ = ac.canonical(HERE)
    path = folder / "responses.jsonl"
    completed = json.loads((folder / "complete.json").read_bytes())
    assert ac.sha(path.read_bytes()) == completed["responses_sha256"]
    responses = ac.read(path)
    assert len(responses) == len(tasks) == completed["physical_generations"]
    assert len({r["completion"]["id"] for r in responses}) == len(tasks)
    assert {TRAIN["request_key"](r) for r in responses} == tasks.keys()
    rows = {k: dict(dataset=k[0], question_id=k[1], group=r["group"]) for k,r in examples.items()}
    for result in responses:
        key = TRAIN["request_key"](result)
        task, example = tasks[key], examples[key[:2]]
        for name in ("prompt_sha256", "context_sha256", "arms", "paragraph_ids"):
            assert result[name] == task[name]
        pool = {p["paragraph_id"]: p for p in example["context"]}
        ids = result["paragraph_ids"]
        assert len(set(ids)) == 5 and ids == [pid for pid in pool if pid in ids]
        text = "\n\n".join(f"[P{i}] {pool[pid]['title'] or ''}\n{pool[pid]['text']}" for i,pid in enumerate(ids,1))
        assert ac.sha(text) == result["context_sha256"]
        assert ac.sha(configs[key[0]]["prompt"].format(context=text, question=example["question"])) == key[-1]
        resp = result["completion"]
        choice = resp["choices"][0]
        assert resp["model"] == configs[key[0]]["model"] and choice["finish_reason"] in {"length", "stop"}
        obj, invalid = ac.parse_output(choice["message"]["content"])
        prediction = "" if obj["insufficient"] else obj["answer"]
        refs = example["references"]
        keep = [r for r in refs if code["normalize"](r)]
        assert keep
        indices = {pool[pid]["idx"] for pid in ids}
        complete = any(set(ref) <= indices for ref in example["gold_sets"])
        outcome = dict(**ac.score(prediction, refs, code), nonempty_reference_em=ac.score(prediction, keep, code)["exact_match"],
                       insufficient=obj["insufficient"], invalid_json=invalid, complete_evidence=complete,
                       prompt_tokens=resp["usage"]["prompt_tokens"], completion_tokens=resp["usage"]["completion_tokens"],
                       prediction=prediction, paragraph_ids=ids, prompt_sha256=key[-1])
        for arm in task["arms"]:
            row = rows[key[:2]]
            assert arm not in row
            row[arm] = outcome
    summary = dict(split="development", pool="ordinary MiniLM", bootstrap_seed=20261130, bootstrap_draws=10000, physical_generations=len(responses),
                   arm_outcomes=completed["arm_outcomes"], datasets={}, input_sha256=hashes)
    assert sum(arm in r for r in rows.values() for arm in ARMS) == completed["arm_outcomes"] == 240
    for ds in DATASETS:
        cohort = [r for (dataset,qid),r in sorted(rows.items()) if dataset == ds]
        assert len(cohort) == 60
        weights = bootstrap(cohort)
        stats = dict(questions=len(cohort), groups=len({r["group"] for r in cohort}), arms={}, panel_minus_first={},
                     identical_contexts=sum(r["first_five"]["paragraph_ids"]==r["panel_five"]["paragraph_ids"] for r in cohort))
        for arm in ARMS:
            stats["arms"][arm] = {m: float(np.mean([r[arm][m] for r in cohort])) for m in
                                  ("f1", "exact_match", "nonempty_reference_em", "insufficient", "invalid_json",
                                   "complete_evidence", "prompt_tokens", "completion_tokens")}
        for m in ("f1", "exact_match"):
            delta = np.array([r["panel_five"][m]-r["first_five"][m] for r in cohort])
            plus, minus = int(sum(delta>1e-12)), int(sum(delta< -1e-12))
            stats["panel_minus_first"][m] = dict(delta=float(delta.mean()), ci95=np.quantile(weights @ delta, [.025,.975]).tolist(),
                                                  gain=plus, loss=minus, tie=len(delta)-plus-minus)
        summary["datasets"][ds] = stats
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (folder / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for k in sorted(rows):
            f.write(json.dumps(rows[k], ensure_ascii=False) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
