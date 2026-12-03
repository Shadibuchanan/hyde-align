import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from model import HERE, STUDY, digest, features, prep, records, select

FROZEN = "a5f7c466ff87d334f21e09b5bfecedc7037432dce9e75d1458c77c79956c49f5"


def measures(selected, gold):
    return dict(complete=int(any(g<=selected for g in gold)),recall=max(len(g&selected)/len(g) for g in gold))


def interval(rows, first, other, metric):
    groups=defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["arms"][first][metric]-r["arms"][other][metric])
    sums=np.array([sum(d) for d in groups.values()])
    counts=np.array([len(d) for d in groups.values()])
    ix=np.random.default_rng(20261201).integers(len(groups),size=(20000,len(groups)))
    return (100*np.quantile(sums[ix].sum(axis=1)/counts[ix].sum(axis=1),[.025,.975])).tolist()


def evaluate(cohort,folder,score_path):
    weights=HERE/"weights.json"
    assert digest(weights)==FROZEN
    learned=json.loads(weights.read_bytes())["models"]
    traces=[r for r in records(score_path) if r.get("cohort",cohort)==cohort]
    selections=[]
    excluded=[]
    for ds in ("musique","qasper"):
        scores={r["qid"]:r for r in traces if r["dataset"]==ds}
        logits={qid:r["logits"] for qid,r in scores.items()}
        if cohort=="fresh":
            inputs=records(folder/(ds+".jsonl"))
            assert scores.keys()=={r["question_id"] for r in inputs}
            matrices={}
            for row in inputs:
                qid=row["question_id"]
                ctx=row["context"]
                assert [p["paragraph_id"] for p in ctx]==scores[qid]["paragraph_ids"]
                assert len(ctx)==len(logits[qid])==min(row["candidate_count"],10)
                if len(ctx)!=10:
                    excluded.append(dict(dataset=ds,qid=qid,candidate_count=len(ctx),reason="Fixed five-of-ten model requires ten candidates"))
                    continue
                matrices[qid]=features(row["question"],ctx,logits[qid])
        else:
            matrices=prep(ds,folder,traces)
        for q,matrix in matrices.items():
            arms={arm:select(matrix,model) for arm,model in learned[ds].items()}
            arms.update(first_five=list(range(5)),reranker=sorted(sorted(range(10),key=lambda i:(-logits[q][i],i))[:5]))
            selections.append(dict(dataset=ds,qid=q,arms=arms))
    selections_path=HERE/(cohort+"-selections.jsonl")
    selection_bytes="".join(json.dumps(s,sort_keys=True)+"\n" for s in selections).encode("utf-8")
    if selections_path.exists():
        assert selections_path.read_bytes()==selection_bytes,"Frozen selections differ"
    else:
        selections_path.write_bytes(selection_bytes)
    data={ds:{r["question_id"]:r for r in records(folder/(ds+".jsonl"))} for ds in ("musique","qasper")}
    output=[]
    for s in records(selections_path):
        r=data[s["dataset"]][s["qid"]]
        gold=[set(g) for g in r["gold_sets"]]
        assert gold and all(gold)
        scored={a:measures({r["context"][i]["idx"] for i in idx},gold) for a,idx in s["arms"].items()}
        output.append(dict(dataset=s["dataset"],qid=s["qid"],group=r["group"],arms=scored))
    out={}
    for ds in data:
        rows=[r for r in output if r["dataset"]==ds]
        assert len(rows)+sum(e["dataset"]==ds for e in excluded)==len(data[ds])
        arms={}
        for arm in rows[0]["arms"]:
            arms[arm]=dict(complete=sum(r["arms"][arm]["complete"] for r in rows),
                           recall=float(np.mean([r["arms"][arm]["recall"] for r in rows])))
        paired={}
        for other in ("reranker","additive","shuffled","first_five"):
            diff=[r["arms"]["full"]["complete"]-r["arms"][other]["complete"] for r in rows]
            paired["full_minus_"+other]=dict(wins=diff.count(1),losses=diff.count(-1),
                                              complete_ci_pp=interval(rows,"full",other,"complete"),
                                              recall_ci_pp=interval(rows,"full",other,"recall"))
        out[ds]=dict(n=len(rows),groups=len({r["group"] for r in rows}),arms=arms,paired=paired)
    summary=dict(cohort=cohort,weights_sha256=FROZEN,selection_sha256=digest(selections_path),excluded=excluded,
                 cross_encoder_sha256=digest(score_path),datasets=out)
    (HERE/(cohort+"-per-question.jsonl")).write_text("".join(json.dumps(r)+"\n" for r in output),encoding="utf-8")
    tmp=HERE/(cohort+"-summary.tmp")
    tmp.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    tmp.replace(HERE/(cohort+"-summary.json"))
    for ds,r in out.items():
        print(cohort,ds,{k:v["complete"] for k,v in r["arms"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--fresh-inputs",type=Path)
    p.add_argument("--fresh-scores",type=Path)
    args=p.parse_args()
    if args.fresh_inputs or args.fresh_scores:
        if not (args.fresh_inputs and args.fresh_scores):
            p.error("Supply both fresh arguments")
        evaluate("fresh",args.fresh_inputs,args.fresh_scores)
    else:
        evaluate("confirmation",STUDY/"confirmation-inputs",HERE.parent/"rerank/scores.jsonl")
