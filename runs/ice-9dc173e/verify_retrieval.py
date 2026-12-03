"""Recompute milestone metrics from the saved gold sets and ordered rankings."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify(folder):
    summary = json.loads((folder / "summary.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    assert summary["status"] == "complete" and not json.loads((folder / "failures.json").read_text())
    ids = summary["evaluation_ids"]
    assert ids == manifest["selected_ids"][:len(ids)] and len(ids) == len(set(ids))
    rows = read_lines(folder / "per_question.jsonl")
    rankings = read_lines(folder / "rankings.jsonl")
    expected = {(i, method) for i in ids for method in summary["methods"]}
    for records in (rows, rankings):
        assert len(records) == len(expected)
        assert {(row["question_id"], row["method"]) for row in records} == expected
    ranked = {(row["question_id"], row["method"]): row for row in rankings}
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        saved = ranked[row["question_id"], row["method"]]
        order = [item["idx"] for item in saved["ranking"]]
        assert row["status"] == "complete" and row["candidate_count"] == len(set(order)) == len(order)
        assert all(math.isfinite(item["score"]) for item in saved["ranking"])
        gold_sets = [set(s) for s in row.get("gold_sets", [row["gold_support_idxs"]])]
        assert all(g and g <= set(order) for g in gold_sets)
        for k in (5, 10):
            top = order[:k]
            scores = {
                f"recall@{k}": max(len(g.intersection(top)) / len(g) for g in gold_sets),
                f"complete_support@{k}": float(any(g.issubset(top) for g in gold_sets)),
                f"ndcg@{k}": max(
                    sum(1 / math.log2(rank + 2) for rank, i in enumerate(top) if i in g)
                    / sum(1 / math.log2(rank + 2) for rank in range(min(k, len(g))))
                    for g in gold_sets
                ),
            }
            for key, score in scores.items():
                assert math.isclose(score, row["metrics"][key], abs_tol=1e-10)
                values[row["method"]][key].append(score)
    for method, entries in values.items():
        assert summary["methods"][method]["count"] == len(ids)
        for key, samples in entries.items():
            assert math.isclose(mean(samples), summary["methods"][method][key], abs_tol=1e-10)
    return {"questions": len(ids), "methods": summary["methods"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    options = parser.parse_args()
    print(json.dumps({str(p): verify(p) for p in options.folders}, indent=2))
