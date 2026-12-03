"""Verify panel reader inputs, then score on the archived references."""
from collections import Counter
import json
from pathlib import Path
import runpy
import sys

import numpy as np

from reader import ARMS, DATASETS, HERE, ac, prepare, request_key


def score(out):
    provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    pool = provenance.get("pool", "filtered")
    configs, inputs, tasks, archived = prepare(pool)
    code, _ = ac.canonical(HERE)
    assert provenance["input_sha256"] == inputs and provenance["reader_config"] == configs
    done = json.loads((out / "complete.json").read_text(encoding="utf-8"))
    responses = out / "responses.jsonl"
    assert ac.sha(responses.read_bytes()) == done["responses_sha256"]
    rows = ac.read(responses)
    assert len(rows) == len(tasks) == done["unique_requests"]
    assert {request_key(r) for r in rows} == tasks.keys()
    assert len({r["completion"]["id"] for r in rows}) == len(rows)
    outcomes = {key: {} for key in archived}
    for r in rows:
        key = request_key(r)
        task = tasks[key]
        for k in ("dataset", "question_id", "arms", "prompt_sha256", "context_sha256", "paragraph_ids"):
            assert r[k] == task[k]
        source = archived[key[:2]]
        ids = r["paragraph_ids"]
        assert len(set(ids)) == 5
        retrieved = {p["paragraph_id"]: p for p in source["context"]}
        ranks = [retrieved[pid]["rank"] for pid in ids]
        assert ranks == sorted(ranks)
        rebuilt = "\n\n".join(f"[P{i}] {retrieved[pid]['title'] or ''}\n{retrieved[pid]['text']}"
                              for i, pid in enumerate(ids, 1))
        assert ac.sha(rebuilt) == r["context_sha256"]
        assert ac.sha(configs[key[0]]["prompt"].format(question=source["question"], context=rebuilt)) == key[2]
        completion = r["completion"]
        choice = completion["choices"][0]
        assert choice["finish_reason"] in {"stop", "length"} and completion["model"] == configs[key[0]]["model"]
        obj, invalid = ac.parse_output(choice["message"]["content"])
        pred = "" if obj["insufficient"] else obj["answer"]
        official = ac.score(pred, source["references"], code)
        valid_refs = [ref for ref in source["references"] if code["normalize"](ref)]
        assert valid_refs
        ids_as_ints = {int(pid.rsplit(":p", 1)[1]) for pid in ids}
        complete = any(set(group) <= ids_as_ints for group in source["gold_sets"])
        scored = dict(**official, nonempty_reference_em=ac.score(pred, valid_refs, code)["exact_match"],
                      invalid_json=invalid, insufficient=obj["insufficient"], prediction=pred,
                      prompt_tokens=completion["usage"]["prompt_tokens"], completion_tokens=completion["usage"]["completion_tokens"],
                      complete_evidence=complete, prompt_sha256=key[2], paragraph_ids=ids)
        for arm in r["arms"]:
            assert arm not in outcomes[key[:2]]
            outcomes[key[:2]][arm] = scored
    grouping = runpy.run_path(str(HERE.parent / "learned-router/router.py"))
    result = dict(pool=pool, physical_generations=len(rows), arm_outcomes=400, input_sha256=inputs, datasets={})
    question_rows = []
    for ds in DATASETS:
        grouped = [dict(id=q, group_keys=grouping["group_keys"](ds, r)) for (d,q),r in archived.items() if d == ds]
        groups = grouping["assign_groups"](grouped)
        cohort = []
        for gr in grouped:
            arms = outcomes[ds, gr["id"]]
            assert set(arms) == set(ARMS)
            cohort.append(dict(dataset=ds, question_id=gr["id"], group=gr["group"], **arms))
        assert len(cohort) == 100
        weights = grouping["cluster_bootstrap"](cohort)
        summary = dict(questions=100, groups=groups["groups"], largest_group=groups["largest_group"],
                       identical_contexts=sum(r["first_five"]["paragraph_ids"]==r["panel_five"]["paragraph_ids"] for r in cohort),
                       arms={}, panel_minus_first={})
        for arm in ARMS:
            cells = [r[arm] for r in cohort]
            summary["arms"][arm] = {m: float(np.mean([r[m] for r in cells])) for m in (
                "f1", "exact_match", "nonempty_reference_em", "insufficient", "invalid_json", "complete_evidence",
                "prompt_tokens", "completion_tokens")}
        for m in ("f1", "exact_match"):
            delta = np.array([r["panel_five"][m] - r["first_five"][m] for r in cohort])
            counts = Counter("gain" if v>1e-12 else "loss" if v < -1e-12 else "tie" for v in delta)
            summary["panel_minus_first"][m] = dict(delta=float(delta.mean()), ci95=np.quantile(weights@delta, [.025,.975]).tolist(),
                                                    **{k:counts[k] for k in ("gain","loss","tie")})
        result["datasets"][ds] = summary
        question_rows.extend(cohort)
    assert done["arm_results"] == len(question_rows)*2 == 400
    (out / "summary.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for r in question_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
