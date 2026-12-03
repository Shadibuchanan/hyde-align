"""Check all contexts and answer scores, then compute paired paper-level intervals."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "followups"))
import answer_control as ac


def summarize(folder):
    source = ac.read(HERE.parent / "fusion/qasper_top10.jsonl")
    targets = {(r["question_id"], r["method"]): [p["paragraph_id"] for p in r["ranking"]] for r in source}
    archived = HERE.parents[1] / "followups/ice-inputs/runs/qasper-answers/hyde.jsonl"
    if not archived.is_file():
        archived = Path("runs/qasper-answers/hyde.jsonl")
    baseline = ac.indexed(ac.read(archived))
    plans = json.loads((HERE.parents[1] / "followups/answer-results/qasper/preparation.json").read_text(encoding="utf-8"))
    gold_sets = {p["question_id"]: p["gold_sets"] for p in plans["plans"]}
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert cfg["ranking_sha256"] == ac.sha((HERE.parent / "fusion/qasper_top10.jsonl").read_bytes())
    code, sha = ac.canonical(HERE)
    assert cfg["scorer"] == sha
    rows = ac.read(folder / "answers.jsonl")
    by = {(r["arm"], r["question_id"]): r for r in rows}
    arms = ["raw", "two_way", "fusion"]
    assert len(by) == len(rows) == 300 and set(by) == {(a, q) for a in arms for q in baseline}
    paper_groups = defaultdict(list)
    for q, old in baseline.items():
        paper = old["context"][0]["paragraph_id"].rsplit(":", 1)[0]
        paper_groups[paper].append(q)
        for arm in arms:
            r = by[arm, q]
            assert r["paper"] == paper and old["references"] == r["references"] and old["question"] == r["question"]
            ids = [p["paragraph_id"] for p in r["context"]]
            expected = [p["paragraph_id"] for p in old["context"]] if arm == "raw" else targets[q, arm]
            assert 0 < len(ids) <= 10 and ids == expected[:len(ids)]
            assert ac.sha(ac.context_bytes(r["context"])) == r["context_sha256"]
            parsed, invalid = ac.parse_output(r["raw_output"])
            assert invalid == r["invalid_json"] and r["prediction"] == ("" if parsed["insufficient"] else parsed["answer"])
            assert all(abs(r[k] - v) < 1e-12 for k, v in ac.score(r["prediction"], old["references"], code).items())
            indices = {int(pid.rsplit(":p", 1)[1]) for pid in ids}
            r["complete"] = any(set(s) <= indices for s in gold_sets[q])
    result = {"questions": len(baseline), "papers": len(paper_groups), "arms": {}, "paired": {}}
    for arm in arms:
        group = [by[arm, q] for q in baseline]
        result["arms"][arm] = {m: mean(float(r[m]) for r in group) for m in ("exact_match", "f1", "insufficient", "invalid_json", "complete")}
    groups = list(paper_groups.values())
    rng = np.random.default_rng(7417094)
    draws = rng.integers(0, len(groups), size=(20000, len(groups)))
    denom = np.array([len(qs) for qs in groups])[draws].sum(axis=1)
    for left, right in [("fusion", "raw"), ("fusion", "two_way"), ("two_way", "raw")]:
        stats = result["paired"][left + "_minus_" + right] = {}
        for m in ("exact_match", "f1"):
            diffs = {q: by[left, q][m] - by[right, q][m] for q in baseline}
            sums = np.array([sum(diffs[q] for q in qs) for qs in groups])
            bounds = np.quantile(sums[draws].sum(axis=1) / denom, [.025, .975])
            stats[m] = dict(delta=mean(diffs.values()), interval=bounds.tolist(),
                            wins=sum(d > 1e-12 for d in diffs.values()), losses=sum(d < -1e-12 for d in diffs.values()))
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
