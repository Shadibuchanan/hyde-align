import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def interval(rows, metric):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    batches = list(groups.values())
    counts = np.asarray([len(g) for g in batches])
    values = {field: np.asarray([sum(r[field] for r in g) for g in batches]) for field in
              ("call", "policy", "jev", "reranker")}
    sampled = np.random.default_rng(651312).integers(len(batches), size=(20000, len(batches)))
    means = {k: v[sampled].sum(axis=1)/counts[sampled].sum(axis=1) for k,v in values.items()}
    baseline = means["reranker"]
    if metric == "matched_random":
        baseline = baseline + means["call"]*(means["jev"]-baseline)
    return (100*np.quantile(means["policy"]-baseline,[.025,.975])).tolist()


def main():
    rerank = HERE.parent / "rerank"
    scored = read(rerank / "scores.jsonl")
    def margin(r):
        ordered = sorted(r["logits"],reverse=True)
        return ordered[4] - ordered[5]
    cutoffs = {ds: statistics.median(margin(r) for r in scored if r["cohort"]=="dev" and r["dataset"]==ds)
               for ds in ("musique","qasper")}
    gates = {(r["cohort"],r["dataset"],r["qid"]): margin(r)<cutoffs[r["dataset"]] for r in scored}
    evidence = read(rerank / "per_question.jsonl")
    assert len(evidence)==len(gates)==240
    results = {"cutoffs":cutoffs}
    outputs = []
    for cohort, folder in (("dev","jev/heldout"),("confirmation","confirmation/results")):
        usage = {(r["dataset"],r["question_id"]):r["usage"] for r in read(STUDY / folder / "decisions.jsonl")}
        for ds in cutoffs:
            rows = []
            for r in evidence:
                if r["cohort"]!=cohort or r["dataset"]!=ds:
                    continue
                call = gates[cohort,ds,r["qid"]]
                j, baseline = int(r["jev"]["complete"]),int(r["reranker"]["complete"])
                tokens = usage[ds,r["qid"]]
                rows.append(dict(cohort=cohort,dataset=ds,qid=r["qid"],group=r["group"],call=call,jev=j,
                                 reranker=baseline,policy=j if call else baseline,
                                 selector_input=tokens["input_tokens"],selector_output=tokens["output_tokens"]))
            assert len(rows)==60
            outputs.extend(rows)
            total = {k:sum(r[k] for r in rows) for k in ("call","jev","reranker","policy")}
            random = total["reranker"] + total["call"]/60*(total["jev"]-total["reranker"])
            results[cohort+"/"+ds] = dict(n=60,**total,random_expected=random,
                vs_reranker_gains=sum(r["policy"]>r["reranker"] for r in rows),
                vs_reranker_losses=sum(r["policy"]<r["reranker"] for r in rows),
                vs_reranker_interval_pp=interval(rows,"reranker"),vs_random_interval_pp=interval(rows,"matched_random"),
                selector_input_tokens_skipped=sum(r["selector_input"] for r in rows if not r["call"]),
                selector_output_tokens_skipped=sum(r["selector_output"] for r in rows if not r["call"]))
    (HERE/"per_question.jsonl").write_text("".join(json.dumps(r)+"\n" for r in outputs),encoding="utf-8")
    tmp=HERE/"summary.tmp"
    tmp.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    tmp.replace(HERE/"summary.json")


if __name__=="__main__":
    main()
