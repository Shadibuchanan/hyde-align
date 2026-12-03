"""Score raw receipts and report only balanced, paired rank blocks."""
from collections import Counter
from statistics import mean
import numpy as np

from design import DATASETS, HERE, WEIGHTS, ac, persist


def raw_score(task, size, item, code):
    raw=item["receipt"]
    assert item["prompt_hash"]==task["prompt_hash"] and raw["model"]==WEIGHTS[size]
    choice=raw["choices"][0]
    assert choice["finish_reason"] in ("stop","length")
    usage=raw["usage"]
    assert usage["prompt_tokens"]+usage["completion_tokens"]<=8192
    parsed,bad=ac.parse_output(choice["message"]["content"])
    pred="" if parsed["insufficient"] else parsed["answer"]
    scores=ac.score(pred,task["refs"],code)
    return dict(**scores,insufficient=parsed["insufficient"],invalid_json=bad,
                prompt_tokens=usage["prompt_tokens"],completion_tokens=usage["completion_tokens"],prediction=pred)


def interval(values, groups):
    values=np.asarray(values,dtype=float)
    keys,group_id=np.unique(groups,return_inverse=True)
    result=dict(delta=float(values.mean()),wins=int((values>1e-12).sum()),losses=int((values< -1e-12).sum()))
    if len(keys)>=2:
        draws=np.random.default_rng(9137).integers(len(keys),size=(20000,len(keys)))
        bootstrap=np.bincount(group_id,weights=values)[draws].sum(axis=1)/np.bincount(group_id)[draws].sum(axis=1)
        result["ci95"]=np.quantile(bootstrap,[.025,.975]).tolist()
    return result


def summarize(tasks, receipts, code, status):
    rows={}
    for t in tasks:
        pair=(t["rank"],t["dataset"])
        row=rows.setdefault(pair,dict(rank=t["rank"],dataset=t["dataset"],qid=t["qid"],group=t["group"],arms={}))
        for size in WEIGHTS:
            item=receipts.get((size,t["prompt_hash"]))
            if item:
                row["arms"][size+"/"+t["arm"]]=raw_score(t,size,item,code)
    assert len(rows)==120
    masks={size:{rank for rank in range(60) if all(size+"/"+a in rows[rank,ds]["arms"] for ds in DATASETS for a in ("jev","bge"))}
           for size in WEIGHTS}
    masks["interaction"]=masks["3B"]&masks["1.5B"]
    origins=Counter((size,rec["origin"]) for (size,_),rec in receipts.items())
    summary=dict(status=status,planned_questions=120,planned_questions_per_dataset=60,planned_arm_outcomes=480,
                 physical_receipts=len(receipts),physical_by_origin={s+"/"+o:n for (s,o),n in origins.items()},
                 observed_arm_outcomes=sum(len(r["arms"]) for r in rows.values()),strata={})
    text=["# Reader size and evidence selection","",
          f"The run is {status}. It contains {summary['physical_receipts']} distinct model-and-prompt receipts and "
          f"{summary['observed_arm_outcomes']} of 480 planned arm outcomes. Each dataset contains 60 questions.",
          "","| Dataset | Reader | Complete paired questions | Jev F1 | BGE F1 | Jev minus BGE in points [95% interval] |",
          "| --- | --- | ---: | ---: | ---: | --- |"]
    for ds in DATASETS:
        stats=summary["strata"][ds]={}
        for size in WEIGHTS:
            unbalanced=[r for (_,d),r in rows.items() if d==ds and all(size+"/"+a in r["arms"] for a in ("jev","bge"))]
            ranked=[rows[k,ds] for k in sorted(masks[size])]
            section=stats[size]=dict(complete_pairs_available=len(unbalanced),balanced_pairs=len(ranked),
                    incomplete_pairs=60-len(unbalanced),excluded_unbalanced_pairs=len(unbalanced)-len(ranked),
                    clusters=len({r["group"] for r in ranked}),arms={},paired={})
            if not ranked:
                text.append(f"| {ds} | {size} | 0/60 | | | |")
                continue
            for a in ("jev","bge"):
                arm=size+"/"+a
                section["arms"][a]={m:mean(r["arms"][arm][m] for r in ranked) for m in
                    ("f1","exact_match","insufficient","invalid_json","prompt_tokens","completion_tokens")}
            for m in ("f1","exact_match"):
                section["paired"][m]=interval([r["arms"][size+"/jev"][m]-r["arms"][size+"/bge"][m] for r in ranked],
                                               [r["group"] for r in ranked])
            f=section["paired"]["f1"]
            ci=" ["+", ".join(f"{100*x:+.1f}" for x in f["ci95"])+"]" if "ci95" in f else ""
            text.append(f"| {ds} | {size} | {len(ranked)}/60 | {100*section['arms']['jev']['f1']:.1f} | "
                        f"{100*section['arms']['bge']['f1']:.1f} | {100*f['delta']:+.1f}{ci} |")
        ranked=[rows[k,ds] for k in sorted(masks["interaction"])]
        stats["interaction"]=dict(balanced_pairs=len(ranked),clusters=len({r["group"] for r in ranked}))
        if ranked:
            deltas=[(r["arms"]["3B/jev"]["f1"]-r["arms"]["3B/bge"]["f1"])-
                    (r["arms"]["1.5B/jev"]["f1"]-r["arms"]["1.5B/bge"]["f1"]) for r in ranked]
            stats["interaction"]["f1"]=interval(deltas,[r["group"] for r in ranked])
    text+=["","The interaction is the within-question change in the Jev-minus-BGE effect when moving from 1.5B to 3B."]
    for ds in DATASETS:
        cross=summary["strata"][ds]["interaction"]
        if cross["balanced_pairs"]:
            f=cross["f1"]
            ci=" ["+", ".join(f"{100*x:+.1f}" for x in f["ci95"])+"]" if "ci95" in f else ""
            text.append(f"{ds} contributed {cross['balanced_pairs']}/60 paired questions, with a change of {100*f['delta']:+.1f} F1 points{ci}.")
        else:
            text.append(f"{ds} contributed 0/60 four-arm paired questions.")
    text+=["","Intervals use paired cluster resampling with the study's existing groups. "
           "Five-rank scheduling blocks alternate readers. Each reported rank has both selectors for one question from each dataset. "
           "[Protocol](protocol.md) · [Denominators and metrics](summary.json) · [Per-question outcomes](per_question.jsonl)"]
    persist(HERE/"per_question.jsonl",list(rows.values()))
    persist(HERE/"summary.json",summary)
    temp=HERE/"results.md.tmp"
    temp.write_bytes(("\n".join(text)+"\n").encode())
    temp.replace(HERE/"results.md")
    return summary
