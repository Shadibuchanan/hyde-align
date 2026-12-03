"""Independently reconstruct ratings, evidence, rank/display tie choices and overlap."""
from contextlib import closing
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sqlite3

HERE=Path(__file__).resolve().parent
UP=HERE.parent
def load(p):
    return json.loads(p.read_bytes())
def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def raw(folder,checkpoint,pin):
    with closing(sqlite3.connect((folder/checkpoint).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        assert dict(db.execute("select * from info"))["protocol"]==sha(folder/pin)
        return {k:json.loads(v) for k,v in db.execute("select prompt,value from completions")}

def verify():
    tasks=lines(HERE/"tasks.jsonl")
    fixed=load(HERE/"frozen.json")
    for p,dig in fixed["input_hashes"].items():assert sha(UP/p)==dig
    assert hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()==fixed["manifest_sha256"]
    values=raw(HERE,"checkpoint.sqlite3","frozen.json")
    joints={**raw(UP/"display-control","rotation.sqlite3","frozen.json"),
            **raw(UP/"local-selector","checkpoint.sqlite3","frozen.json")}
    summary=load(HERE/"summary.json"); per=lines(HERE/"per-question.jsonl")
    cases={(c,ds,r["question_id"]):r for c,g in (("dev","validation"),("confirmation","confirmation-inputs"))
           for ds in ("musique","qasper") for r in lines(UP.parent/g/(ds+".jsonl"))}
    by={(r["cohort"],r["dataset"],r["qid"]):r for r in per}
    assert len(values)==summary["physical_receipts"] and set(values)=={t["body_sha256"] for t in tasks[:len(values)]}
    n=len(values)//8*4
    stats={order:{a:[] for a in ("rating_rank","rating_display","uniform_cut_tie","joint","retrieval")} for order in ("original","rotated")}
    for j,t in enumerate(tasks[:len(values)]):
        key=tuple(t[k] for k in ("cohort","dataset","qid"))
        row=cases[key];order=t["order"];obs=by[key][order]
        rr=values[t["body_sha256"]];rec=rr["receipt"];raw_content=rec["choices"][0]["message"]["content"]
        try: v=json.loads(raw_content)["ratings"]
        except (KeyError,TypeError,ValueError):v=None
        if type(v) is not list or len(v)!=10 or not all(type(a)is int and a in range(4) for a in v):v=None
        assert v==rr["ratings"]==obs["ratings"] and rec["usage"]["completion_tokens"]>0
        pos=t["displayed_positions"];score_by_rank={p:v[i] for i,p in enumerate(pos)} if v is not None else {}
        candidates=list(combinations(range(10),5))
        if v is not None:
            utility=[sum(score_by_rank[i] for i in ids) for ids in candidates]
            best=max(utility);optimal=[c for c,u in zip(candidates,utility) if u==best]
            primary=min(optimal)
            alternative=min(optimal,key=lambda c:sorted(pos.index(i) for i in c))
        else:
            primary=alternative=tuple(range(5));optimal=[primary]
        assert sorted(primary)==obs["indices"]["rating_rank"] and sorted(alternative)==obs["indices"]["rating_display"]
        assert len(optimal)==obs["n_equivalent"] and (len(optimal)>1)==obs["cut_tie"]
        joint=joints[t["joint_sha256"]]
        assert joint["indices"]==obs["indices"]["joint"]
        def evidence(c):
            selected={row["context"][i]["idx"] for i in c}
            frac=max(len(set(g)&selected)/len(g) for g in row["gold_sets"])
            return int(frac==1),frac
        for a,c in (("rating_rank",primary),("rating_display",alternative),("joint",joint["indices"]),("retrieval",range(5)),
                    ("uniform_cut_tie",None)):
            if c is not None:
                complete,recall=evidence(c)
            else:
                cel,rel=zip(*(evidence(h) for h in optimal));complete=sum(cel)/len(cel);recall=sum(rel)/len(rel)
            actual=obs["metrics"][a]
            assert abs(complete-actual["complete"])<1e-10 and abs(recall-actual["recall"])<1e-10
            if j<2*n:stats[order][a].append(complete)
    for order,arms in stats.items():
        if n:
            for a,val in arms.items():assert abs(sum(val)-summary["pooled"][order]["metrics"][a]["complete"])<1e-9
    for arm in ("rating_rank","rating_display","joint","retrieval"):
        if n:
            s=summary["pooled"]["stability"][arm]
            for field in ("paragraph_ids","labels"):
                assert s[field]==sum(len(set(p["original"][field][arm])&set(p["rotated"][field][arm])) for p in per[:n])
    print(f"Verified {len(values)} raw rating responses, {n} balanced pairs, all 252 candidate subsets per valid response, both tie breaks, joint comparisons, evidence, and stability.")

if __name__=="__main__":verify()
