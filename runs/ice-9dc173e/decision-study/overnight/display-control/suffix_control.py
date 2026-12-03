"""Score a separately frozen fresh suffix without changing the primary control tables."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
import sys
import time

from design import HERE, ROOT, rows, save, sha
from score import interval, metrics, receipts, verified


def score_suffix():
    fresh=ROOT/"fresh-open"; recovery=fresh/"recovery"; path=recovery/"checkpoint.sqlite3"
    if not path.exists():
        return 0
    plan=json.loads((recovery/"frozen.json").read_bytes())
    digest=sha(recovery/"frozen.json")
    assert digest=="879adb7beb2d9d44217d591a493d28a6bd7dd6bab25ec447a9ca22e50d353a51"
    manifest=rows(fresh/"tasks.jsonl")[64:]
    assert [t["body_sha256"] for t in manifest]==plan["suffix"] and len(manifest)==42
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        assert dict(db.execute("SELECT * FROM info"))["protocol"]==digest
        raw={h:json.loads(s) for h,s in db.execute("SELECT * FROM selectors")}
    assert set(raw).issubset(plan["suffix"])
    primary=receipts(fresh/"selector.sqlite3",fresh/"requests-frozen.json")
    assert primary.keys().isdisjoint(raw)
    sources={(ds,r["question_id"]):r for ds in ("musique","qasper") for r in rows(fresh/(ds+".jsonl"))}
    output=[];groups=defaultdict(list)
    for t in manifest:
        h=t["body_sha256"]
        if h not in raw:continue
        ds,q=t["dataset"],t["qid"]; r=sources[ds,q]
        labels,pos=verified(t,raw[h])
        base=sorted(t["displayed_positions"][:5])
        s=dict(dataset=ds,qid=q,group=r["group"],body_sha256=h,labels=labels,equal=pos==base,
               qwen_positions=pos,first_displayed_positions=base,metrics={"qwen":metrics(r,pos),"display_first":metrics(r,base)})
        groups[ds].append(s);output.append(s)
    if not output:return 0
    stats={}
    lines=["# First five displayed on the separate fresh suffix","",
           f"This exploratory comparison covers {len(output)} of 42 eligible suffix questions. Each question has a raw Qwen selection from the optional recovery study. The primary fresh control retains its original 64-question denominator.","",
           "| Dataset | Observed | Qwen complete | First displayed complete | Identical sets | Qwen / display recall |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for ds,rs in groups.items():
        n=len(rs)
        arms={arm:dict(complete=sum(r["metrics"][arm]["complete"] for r in rs),
                       mean_recall=sum(r["metrics"][arm]["recall"] for r in rs)/n) for arm in ("qwen","display_first")}
        v=stats[ds]=dict(n=n,identical_sets=sum(r["equal"] for r in rs),arms=arms,
                         paired={m:interval(rs,"qwen",m) for m in ("complete","recall")})
        a,b=arms["qwen"],arms["display_first"]
        lines.append(f"| {ds} | {n} | {a['complete']} | {b['complete']} | {v['identical_sets']} | {a['mean_recall']:.2%} / {b['mean_recall']:.2%} |")
    save(HERE/"suffix-per-question.jsonl",output);save(HERE/"suffix-summary.json",stats)
    (HERE/"suffix-results.md").write_bytes(("\n".join(lines)+"\n").encode())
    return len(output)


if __name__=="__main__":
    if "--watch" in sys.argv:
        last=-1
        path=ROOT/"fresh-open/recovery/checkpoint.sqlite3"
        end=datetime.fromisoformat("2026-12-01T16:04:00+00:00").timestamp()
        while True:
            count=0
            if path.exists():
                with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=3)) as db:
                    if db.execute("select count(*) from sqlite_master where name='selectors'").fetchone()[0]:
                        count=db.execute("select count(*) from selectors").fetchone()[0]
            if count!=last:
                verified_count=score_suffix() if count else 0
                save(HERE/"suffix-progress.json",dict(receipts=verified_count,target=42,utc=datetime.now(timezone.utc).isoformat()))
                last=verified_count
            if count==42 or time.time()>=end:
                print(last,"verified suffix receipts")
                break
            time.sleep(min(45,max(0,end-time.time())))
    else:
        print(score_suffix(),"verified suffix receipts")
