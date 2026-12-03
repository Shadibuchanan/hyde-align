"""Replay matched decisions from immutable local selector receipts."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import sqlite3
import sys

import numpy as np

from design import BASE, HERE, ROOT, STUDY, ORIGINAL, rows, save, sha


def receipts(path, protocol):
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        assert dict(db.execute("SELECT * FROM info"))["protocol"] == sha(protocol)
        return {h:json.loads(v) for h,v in db.execute("SELECT * FROM completions")}


def verified(t, saved):
    h = t["body_sha256"]
    assert saved["body_sha256"] == h
    response = saved["receipt"]
    assert response["model"] == BASE["MODEL"] and len(response["choices"]) == 1
    choice = response["choices"][0]
    assert choice["finish_reason"] in ("length","stop") and response["usage"]["prompt_tokens"] > 0
    try:
        labels = list(BASE["jev"].OPTIONS[json.loads(choice["message"]["content"])["evidence_set"]])
    except (KeyError, TypeError, ValueError):
        labels = []
    indices = sorted(t["displayed_positions"][i-1] for i in labels) if labels else list(range(5))
    assert (labels,indices,not labels) == (saved["labels"],saved["indices"],saved["fallback"])
    assert len(indices) == len(set(indices)) == 5
    return labels, indices


def metrics(r, positions):
    selected = {r["context"][i]["idx"] for i in positions}
    recalls = [sum(idx in selected for idx in g)/len(g) for g in r["gold_sets"]]
    return dict(complete=int(1 in recalls), recall=max(recalls))


def interval(rs, arm, metric):
    delta = np.array([r["metrics"][arm][metric] - r["metrics"]["display_first"][metric] for r in rs])
    groups, membership = np.unique([r["group"] for r in rs],return_inverse=True)
    v = dict(delta=delta.mean(), gains=int((delta>0).sum()), losses=int((delta<0).sum()), ci95=None)
    if len(groups)>=2:
        draws=np.random.default_rng(9137).integers(len(groups),size=(20000,len(groups)))
        boot=np.bincount(membership,weights=delta)[draws].sum(axis=1)/np.bincount(membership)[draws].sum(axis=1)
        v["ci95"]=np.quantile(boot,[.025,.975]).tolist()
    return v


def score():
    sources = [("dev",STUDY/"validation",STUDY/"jev/heldout"),
               ("confirmation",STUDY/"confirmation-inputs",STUDY/"confirmation/results"),
               ("fresh",ROOT/"fresh-open",None)]
    cached = receipts(ORIGINAL/"checkpoint.sqlite3",ORIGINAL/"frozen.json")
    original_tasks = rows(ORIGINAL/"tasks.jsonl")
    fresh = ROOT/"fresh-open"
    fresh_tasks=rows(fresh/"tasks.jsonl") if (fresh/"tasks.jsonl").exists() else []
    fresh_cache=receipts(fresh/"selector.sqlite3",fresh/"requests-frozen.json")
    manifest={t["body_sha256"]:t for t in original_tasks + fresh_tasks}
    assert set(cached).isdisjoint(fresh_cache) and cached.keys()|fresh_cache.keys() <= manifest.keys()
    saved={**cached,**fresh_cache}
    scored=[]
    grouped=defaultdict(list)
    plans=Counter((t["cohort"],t["dataset"]) for t in manifest.values())
    for c,source,selector in sources:
        if c=="fresh" and not fresh_tasks:
            continue
        jev = {(r["dataset"],r["question_id"]):set(r["selected_ids"]) for r in rows(selector/"decisions.jsonl")} if selector else {}
        cases = {(ds,r["question_id"]):r for ds in ("musique","qasper") for r in rows(source/(ds+".jsonl"))}
        for h,t in manifest.items():
            if t["cohort"]!=c or h not in saved:
                continue
            ds,q=t["dataset"],t["qid"]
            r=cases[ds,q]
            ctx=r["context"]
            displayed=sorted(range(10),key=lambda i:BASE["jev"].sha("panel-v1/"+ds+"/"+q+"/"+ctx[i]["paragraph_id"]))
            assert displayed==t["displayed_positions"]
            labels,idx=verified(t,saved[h])
            arm={"display_first":sorted(displayed[:5]),"qwen":idx}
            if jev:
                arm["jev"]=[i for i,p in enumerate(ctx) if p["paragraph_id"] in jev[ds,q]]
                assert len(arm["jev"])==5
            result=dict(cohort=c,dataset=ds,qid=q,group=r["group"],prompt_hash=h,labels=labels,fallback=not labels,
                        indices=arm,metrics={a:metrics(r,pos) for a,pos in arm.items()})
            grouped[c,ds].append(result);scored.append(result)
    lines=["# First five displayed versus model selections","","Each row uses the same questions for every available arm. First displayed uses the frozen blinded order. Counts show complete annotated evidence. Agreements count exactly identical five-paragraph sets.","",
           "| Cohort | Dataset | Observed / planned | First displayed | Qwen | Jev | Qwen agrees with display | Qwen minus display, pp (95% CI) | Jev minus display, pp (95% CI) |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    summary={}
    for k in sorted(plans):
        rs=grouped[k]; n=len(rs)
        s=summary["/".join(k)]={"observed":n,"planned":plans[k]}
        if not n:
            lines.append(f"| {k[0]} | {k[1]} | 0 / {plans[k]} | pending | pending | pending | pending | pending | pending |")
            continue
        arms=list(rs[0]["metrics"])
        s.update(arms={a:{"complete":sum(r["metrics"][a]["complete"] for r in rs),
                          "mean_recall":np.mean([r["metrics"][a]["recall"] for r in rs])} for a in arms},
                 paired={a+"_minus_display":{m:interval(rs,a,m) for m in ("complete","recall")} for a in arms if a!="display_first"},
                 exact_set_agreements={a:sum(r["indices"][a]==r["indices"]["display_first"] for r in rs) for a in arms if a!="display_first"},
                 numeric_first_five=sum(r["labels"]==[1,2,3,4,5] for r in rs),fallbacks=sum(r["fallback"] for r in rs))
        delta=s["paired"]["qwen_minus_display"]["complete"]; ci=delta["ci95"]
        pair=f"{100*delta['delta']:+.2f}"+(f" ({100*ci[0]:+.2f} to {100*ci[1]:+.2f})" if ci else "")
        jpair="unobserved"
        if "jev" in arms:
            jd=s["paired"]["jev_minus_display"]["complete"]; ji=jd["ci95"]
            jpair=f"{100*jd['delta']:+.2f}"+(f" ({100*ji[0]:+.2f} to {100*ji[1]:+.2f})" if ji else "")
        totals=s["arms"]; j=totals["jev"]["complete"] if "jev" in totals else "unobserved"
        lines.append(f"| {k[0]} | {k[1]} | {n} / {plans[k]} | {totals['display_first']['complete']} | {totals['qwen']['complete']} | {j} | {s['exact_set_agreements']['qwen']} | {pair} | {jpair} |")
    lines.extend(["","The fresh cohort has no hosted Jev decisions. The control was prompted by the first 35 archived-cohort Qwen decisions. A high agreement measures sensitivity to which paragraphs received labels 1 through 5. The control alone cannot identify the cause. [Frequency, recall and paired comparisons](control-summary.json) and [question-level positions](control-per-question.jsonl)."])
    save(HERE/"control-per-question.jsonl",scored);save(HERE/"control-summary.json",summary)
    (HERE/"results.md").write_bytes(("\n".join(lines)+"\n").encode())
    return summary


if __name__=="__main__":
    for k,v in score().items():
        print(k,v["observed"],v["planned"],v.get("exact_set_agreements",{}))
