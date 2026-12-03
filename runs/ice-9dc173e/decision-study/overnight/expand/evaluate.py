"""Score the frozen wider-search decision after all blind cross-encoder predictions finish."""
import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def joined(path):
    rows = lines(path)
    keyed = {(r["cohort"], r["dataset"], r["qid"]): r for r in rows}
    assert len(keyed) == len(rows) == 240
    return keyed


def complete(choice, gold):
    return int(any(set(support) <= set(choice) for support in gold))


def interval(items, metric):
    groups = defaultdict(list)
    for r in items:
        groups[r["group"]].append(r[metric])
    sums = np.array([sum(x) for x in groups.values()])
    sizes = np.array([len(x) for x in groups.values()])
    draws = np.random.default_rng(20261201).integers(len(groups), size=(20000, len(groups)))
    return (100 * np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975])).tolist()


def evaluate():
    inside = joined(HERE.parent / "rerank/scores.jsonl")
    diagnostics = joined(HERE.parent / "decision/diagnostics.jsonl")
    run = hashlib.sha256((HERE / "score_outside.py").read_bytes()).hexdigest() + "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"
    with closing(sqlite3.connect(f"file:{(HERE / 'outside.sqlite3').as_posix()}?mode=ro", uri=True)) as db:
        outside = {(c, d, q): {int(i): s for i, s in json.loads(scores).items()}
                   for c, d, q, scores in db.execute("select cohort,dataset,qid,scores from predictions where run=?", (run,))}
    assert inside.keys() == outside.keys() == diagnostics.keys()
    output = []
    summaries = {}
    for cohort, folder in (("dev", "validation"), ("confirmation", "confirmation-inputs")):
        for dataset in ("musique", "qasper"):
            sample = []
            for r in lines(STUDY / folder / (dataset + ".jsonl")):
                qid = r["question_id"]
                k = cohort, dataset, qid
                idx = [p["idx"] for p in r["context"]]
                trace, decision = inside[k], diagnostics[k]
                assert trace["paragraph_ids"] == [p["paragraph_id"] for p in r["context"]]
                pool = dict(zip(idx, trace["logits"], strict=True))
                assert not pool.keys() & outside[k].keys()
                pool.update(outside[k])
                assert len(pool) == r["candidate_count"]
                original = [idx[i] for i in decision["map"]]
                rank = sorted(pool, key=lambda i: (-pool[i], idx.index(i) if i in idx else 10 + i))
                kept = [idx[i] for i in sorted(decision["map"], key=lambda i: (-decision["counts_by_rank"][i], i))[:3]]
                hybrid = kept + [i for i in rank if i not in kept][:2]
                wide, narrow = rank[:5], [idx[i] for i in trace["indices"]]
                do_widen = decision["widened"]
                strategies = dict(jev=original, narrow=narrow, full=wide, hybrid=hybrid,
                                  gate_full=wide if do_widen else original, gate_hybrid=hybrid if do_widen else original)
                assert all(len(v) == len(set(v)) == 5 for v in strategies.values())
                scored = {strategy: complete(selection, r["gold_sets"]) for strategy, selection in strategies.items()}
                sample.append(dict(cohort=cohort,dataset=dataset,qid=qid,group=r["group"],widened=do_widen,
                                   outside_pairs=len(outside[k]),selections=strategies,**scored))
            n = len(sample)
            rate = sum(r["widened"] for r in sample) / n
            sums = {arm: sum(r[arm] for r in sample) for arm in strategies}
            summary = dict(n=n,group_count=len({r["group"] for r in sample}),widened=round(rate*n),complete=sums,
                           outside_pairs=sum(r["outside_pairs"] for r in sample),
                           gate_extra_pairs=sum(r["widened"]*r["outside_pairs"] for r in sample),
                           random_expected_extra_pairs=rate*sum(r["outside_pairs"] for r in sample))
            for alternative in ("full","hybrid"):
                chosen = "gate_" + alternative
                for r in sample:
                    r["gate_delta"] = r[chosen] - r["jev"]
                    r["gate_vs_random_delta"] = r["gate_delta"] - rate*(r[alternative] - r["jev"])
                summary[chosen] = dict(gains=sum(r["gate_delta"] > 0 for r in sample), losses=sum(r["gate_delta"] < 0 for r in sample),
                                        interval_pp=interval(sample, "gate_delta"),
                                        uniform_expected=sums["jev"] + rate*(sums[alternative]-sums["jev"]))
            for r in sample:
                del r["gate_delta"], r["gate_vs_random_delta"]
            summaries[f"{cohort}/{dataset}"] = summary
            output.extend(sample)
    assert len(output) == len(inside)
    (HERE / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in output), encoding="utf-8")
    temporary = HERE / "summary.tmp"
    temporary.write_text(json.dumps(summaries, indent=2) + "\n",encoding="utf-8")
    temporary.replace(HERE / "summary.json")
    print(json.dumps(summaries))


if __name__ == "__main__":
    evaluate()
