"""Verify the frozen selector inputs and evaluate against annotated evidence."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import numpy as np
from evidence_selector import HERE, cohort, sha, tasks


def metrics(ids, gold):
    recalls = [len(ids & g)/len(g) for g in gold]
    return {"recall": max(recalls), "complete": float(max(recalls) == 1)}


def bootstrap(values, groups):
    keys = sorted(set(groups))
    sums = np.array([sum(x for x,g in zip(values,groups) if g==k) for k in keys])
    sizes = np.array([groups.count(k) for k in keys])
    draws = np.random.default_rng(9137).integers(0,len(keys),size=(20000,len(keys)))
    return np.quantile(sums[draws].sum(axis=1)/sizes[draws].sum(axis=1),[.025,.975]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=["filtered","dense","validation"], default="filtered")
    parser.add_argument("--validation-dataset", choices=["musique","qasper"])
    args = parser.parse_args()
    source = args.pool
    assert (source == "validation") == bool(args.validation_dataset)
    datasets = (args.validation_dataset,) if args.validation_dataset else ("musique","qasper")
    folder = HERE if source == "filtered" else HERE/"dense"
    if args.validation_dataset:
        folder = HERE.parent/"validation"/args.validation_dataset
    decisions = [json.loads(s) for s in (folder/"decisions.jsonl").read_text().splitlines()]
    by = {(r["dataset"],r["question_id"]):r for r in decisions}
    n = 60 if source=="validation" else 100
    assert len(by) == len(decisions) == len({r["request_id"] for r in decisions}) == n*len(datasets)
    frozen = {(d,q):(sha(msg),order,first) for d,q,msg,order,first in tasks(source,datasets)}
    assert by.keys() == frozen.keys()
    groups = {(r["dataset"].lower(),r["id"]):r["group"] for r in
              map(json.loads,(HERE.parent/"learned-router/decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    summary = {}
    per_question = []
    for ds in datasets:
        rows = []
        for r in cohort(ds,source):
            q = r["question_id"]
            decision = by[ds,q]
            digest,order,first = frozen[ds,q]
            assert digest == decision["prompt_hash"] and order == decision["display_order"]
            chosen = decision["selected_ids"]
            assert len(set(chosen)) == len(chosen) == 5 and set(chosen)<=set(order)
            if decision.get("used_bypass"):
                assert chosen == first
            idx = lambda ids: {int(pid.rsplit(":p",1)[1]) for pid in ids}
            gold = [set(g) for g in r["gold_sets"]]
            longest = sorted(r["context"],key=lambda p:-len(p["text"].split()))[:5]
            null = [metrics(set(c), gold) for c in combinations(sorted(idx(order)),5)]
            assert len(null)==252
            group = r["group"] if source=="validation" else groups[ds,q]
            row = dict(dataset=ds,question_id=q,group=group,first=metrics(idx(first),gold),
                       decision=metrics(idx(chosen),gold),longest=metrics(idx([p["paragraph_id"] for p in longest]),gold),
                       random={k:mean(s[k] for s in null) for k in null[0]},
                       ceiling=metrics(idx(order),gold),same_set=set(chosen)==set(first),
                       format_fallback=bool(decision.get("used_bypass")),tokens=decision["usage"]["total_tokens"])
            rows.append(row)
        assert len(rows)==n
        entries = summary[ds] = {a:{m:mean(r[a][m] for r in rows) for m in ["complete","recall"]}
                                  for a in ["first","decision","longest","random","ceiling"]}
        entries["changed_sets"] = sum(not r["same_set"] for r in rows)
        entries["questions"] = n
        entries["invalid_decisions"] = sum(r["format_fallback"] for r in rows)
        entries["gains"] = sum(r["decision"]["complete"] > r["first"]["complete"] for r in rows)
        entries["losses"] = sum(r["decision"]["complete"] < r["first"]["complete"] for r in rows)
        entries["complete_delta_ci"] = bootstrap([r["decision"]["complete"]-r["first"]["complete"] for r in rows],
                                                  [r["group"] for r in rows])
        expected = {"musique":21,"qasper":38} if source == "filtered" else {"musique":20,"qasper":37}
        if source != "validation":
            assert round(100*entries["first"]["complete"])==expected[ds]
        per_question.extend(rows)
    (folder/"per_question.jsonl").write_text("".join(json.dumps(r)+"\n" for r in per_question),encoding="utf-8")
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
