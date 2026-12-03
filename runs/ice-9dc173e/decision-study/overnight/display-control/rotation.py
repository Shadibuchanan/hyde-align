"""Execute and score the frozen rotation after all earlier single-server studies."""
from collections import defaultdict
from contextlib import closing
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import runpy
import sqlite3
import time

from design import BASE, HERE, ORIGINAL, ROOT, STUDY, frozen, rows, save, sha
from score import metrics, receipts, score, verified
from worker import api, remaining, server, verify_runtime


def state(phase, **details):
    save(HERE/"progress.json", dict(status=phase, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), **details))


def ready():
    for folder in ("second-reader","local-selector","fresh-open","reader-size"):
        path=ROOT/folder/"progress.json"
        progress=json.loads(path.read_bytes()) if path.exists() else {}
        if progress.get("status")=="released-partial":
            gate=ROOT/folder
            marker=json.loads((gate/"released-partial.json").read_bytes())
            assert marker["status"]=="released-partial" and marker["released_utc"]
            if folder=="local-selector":
                raw=receipts(gate/"checkpoint.sqlite3",gate/"frozen.json")
                assert marker["stage"]=="archived_local_selector" and marker["protocol_sha256"]==sha(gate/"frozen.json")
                assert marker["receipt_count"]==len(raw) and marker["balanced_questions"]==4*(len(raw)//4)
                assert marker["leftover_receipts"]==len(raw)%4 and marker["receipt_keyset_sha256"]==keyset(raw)
            elif folder=="fresh-open":
                sel=receipts(gate/"selector.sqlite3",gate/"requests-frozen.json")
                ans=receipts(gate/"answer.sqlite3",gate/"answer-frozen.json")
                manifest=rows(gate/"answer-tasks.jsonl") if (gate/"answer-tasks.jsonl").exists() else []
                complete=sum(all(r["prompt_hash"] in ans for r in manifest[i:i+3]) for i in range(0,len(manifest),3))
                assert marker["schema"]=="fresh-open-released-partial-v1" and marker["no_live_server"]
                assert marker["frozen_sha256"]==sha(gate/"requests-frozen.json")
                assert marker["selector_receipts"]==len(sel) and marker["selector_keyset_sha256"]==keyset(sel)
                assert marker["reader_receipts"]==len(ans) and marker["reader_keyset_sha256"]==keyset(ans)
                assert marker["reader_complete_blocks"]==complete and marker["reader_planned_questions"]==len(manifest)//3
            elif folder=="reader-size":
                assert marker["schema"]=="reader-size-released-partial-v1" and marker["no_live_server"]
                assert marker["frozen_sha256"]==sha(gate/"frozen.json") and marker["protocol_sha256"]==sha(gate/"protocol.md")
                size_plan=json.loads((gate/"frozen.json").read_bytes())
                assert marker["physical_target"]==2*size_plan["unique_prompts_per_model"]
                with closing(sqlite3.connect((gate/"checkpoint.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
                    assert dict(db.execute("select * from info"))["protocol"]==marker["frozen_sha256"]
                    assert db.execute("select count(*) from completions").fetchone()[0]==marker["physical_receipts"]
            else:
                raise ValueError("Unexpected partial stage "+folder)
        elif progress.get("status")!="complete":
            return False,folder
    monitor=runpy.run_path(str(ROOT/"runtime-health/watchdog.py"))
    import psutil
    for pid in monitor["inventory"]().get("llama-server.exe",[]):
        try:
            if Path(psutil.Process(pid).exe()) == monitor["SERVER"]:
                return False,"prior Qwen endpoint"
        except psutil.NoSuchProcess:
            pass
    return True,"all earlier jobs complete"


def keyset(raw):
    return sha256("".join(h+"\n" for h in sorted(raw)).encode()).hexdigest()


def report(tasks,phase):
    base=receipts(ORIGINAL/"checkpoint.sqlite3",ORIGINAL/"frozen.json")
    backfilled=receipts(HERE/"original-backfill.sqlite3",HERE/"frozen.json")
    assert base.keys().isdisjoint(backfilled)
    base.update(backfilled)
    rotated=receipts(HERE/"rotation.sqlite3",HERE/"frozen.json")
    assert set(rotated) == {t["body_sha256"] for t in tasks[:len(rotated)]}
    n=(len(rotated)//4)*4
    records={(c,ds,r["question_id"]):r for c,folder in [("dev","validation"),("confirmation","confirmation-inputs")]
             for ds in ("musique","qasper") for r in rows(STUDY/folder/(ds+".jsonl"))}
    grouped=defaultdict(list); output=[]
    missing_original=[]
    for index,t in enumerate(tasks[:n]):
        c,ds,q=t["cohort"],t["dataset"],t["qid"]
        start=4*(index//4)
        if any(v["original_body_sha256"] not in base for v in tasks[start:start+4]):
            missing_original.append([c,ds,q])
            continue
        old=dict(body_sha256=t["original_body_sha256"],displayed_positions=t["original_displayed_positions"])
        ol,oi=verified(old,base[old["body_sha256"]]); rl,ri=verified(t,rotated[t["body_sha256"]])
        r=records[c,ds,q]; ctx=r["context"]
        old_ids=[ctx[i]["paragraph_id"] for i in oi]; new_ids=[ctx[i]["paragraph_id"] for i in ri]
        out=dict(cohort=c,dataset=ds,qid=q,original_sha256=old["body_sha256"],rotation_sha256=t["body_sha256"],
            original_source="rotation backfill" if old["body_sha256"] in backfilled else "sealed archive",
            original_labels=ol,rotated_labels=rl,original_ids=old_ids,rotated_ids=new_ids,
            paragraph_overlap=len(set(old_ids)&set(new_ids)),label_overlap=len(set(ol)&set(rl)) if ol and rl else None,
            both_first_five=(ol==rl==[1,2,3,4,5]),metrics={a:metrics(r,idx) for a,idx in {
                "original_qwen":oi,"original_display_first":old["displayed_positions"][:5],
                "rotated_qwen":ri,"rotated_display_first":t["displayed_positions"][:5]}.items()})
        grouped[c+"/"+ds].append(out);output.append(out)
    summary=dict(status=phase,physical_completions=len(rotated),original_backfill_completions=len(backfilled),
                 balanced_questions=len(output),extra_completed_rotation_rows=len(rotated)-len(output),planned_questions=len(tasks),
                 excluded_from_pairs_because_round_lacks_original=missing_original,strata={})
    lines=["# Half-rotation of blinded paragraph order","",f"Status is {phase}. Completed {len(rotated)} of 32 rotated decisions and {len(backfilled)} missing original-order counterparts. The paired analysis covers {len(output)} questions in four-stratum rounds with receipts under both orders. The sealed archive retains its own denominator."]
    if output:
        valid=[r for r in output if r["label_overlap"] is not None]
        summary["overall"]=dict(questions=len(output),valid_label_pairs=len(valid),
            shared_numeric_labels=sum(r["label_overlap"] for r in valid),shared_original_paragraphs=sum(r["paragraph_overlap"] for r in output),
            identical_numeric_sets=sum(r["label_overlap"]==5 for r in valid),identical_paragraph_sets=sum(r["paragraph_overlap"]==5 for r in output),
            disjoint_paragraph_sets=sum(r["paragraph_overlap"]==0 for r in output),both_first_five=sum(r["both_first_five"] for r in output),
            original_complete=sum(r["metrics"]["original_qwen"]["complete"] for r in output),
            rotated_complete=sum(r["metrics"]["rotated_qwen"]["complete"] for r in output))
        s=summary["overall"]
        lines.extend(["",f"After rotation, Qwen retained {s['shared_numeric_labels']} of {5*len(valid)} numeric label slots and {s['shared_original_paragraphs']} of {5*len(output)} original paragraph slots. Both orders selected labels 1 through 5 on {s['both_first_five']} questions. On those questions the two selected paragraph sets are disjoint by construction. Complete support appeared on {s['original_complete']} questions before rotation and {s['rotated_complete']} after."])
    lines.extend(["","| Cohort / dataset | N | Paragraph overlap / 5 | Label overlap / 5 | Both chose labels 1–5 | Qwen complete, original / rotated | First displayed complete, original / rotated |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name,rs in grouped.items():
        v=summary["strata"][name]={"n":len(rs)}
        for attr in ("paragraph_overlap","label_overlap"):
            xs=[r[attr] for r in rs if r[attr] is not None]
            v[attr]=dict(n=len(xs),sum=sum(xs),mean=sum(xs)/len(xs) if xs else None,identical=sum(x==5 for x in xs))
        v["both_first_five"]=sum(r["both_first_five"] for r in rs)
        v["arms"]={a:dict(complete=sum(r["metrics"][a]["complete"] for r in rs),
                         mean_recall=sum(r["metrics"][a]["recall"] for r in rs)/len(rs)) for a in rs[0]["metrics"]}
        a=v["arms"]; label=v["label_overlap"]["mean"]
        lines.append(f"| {name} | {len(rs)} | {v['paragraph_overlap']['mean']:.2f} | {label if label is None else format(label,'.2f')} | {v['both_first_five']} | {a['original_qwen']['complete']} / {a['rotated_qwen']['complete']} | {a['original_display_first']['complete']} / {a['rotated_display_first']['complete']} |")
    lines.extend(["","Paragraph overlap compares actual paragraph identities. Label overlap compares numeric labels after relabeling. Each reported row uses identical questions for both orders. [Paired raw identities and evidence](rotation-per-question.jsonl) and [frozen protocol](protocol.md)."])
    save(HERE/"rotation-per-question.jsonl",output);save(HERE/"rotation-summary.json",summary)
    (HERE/"rotation-results.md").write_bytes(("\n".join(lines)+"\n").encode())


def main():
    tasks=frozen()
    prior_rotation=receipts(HERE/"rotation.sqlite3",HERE/"frozen.json")
    if len(prior_rotation)==len(tasks):
        score();report(tasks,"complete");state("complete",completed=len(prior_rotation),target=len(tasks));return
    report(tasks,"queued")
    prior=(-1,-1)
    while remaining()>0:
        count=[]
        for path in (ORIGINAL/"checkpoint.sqlite3",ROOT/"fresh-open/selector.sqlite3"):
            if not path.exists():count.append(0);continue
            with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=5)) as source:
                count.append(source.execute("select count(*) from completions").fetchone()[0])
        count=tuple(count)
        if count!=prior:
            score(); prior=count
        ok,reason=ready()
        if ok:
            break
        state("queued",awaiting=reason, matched_archived=count[0], matched_fresh=count[1], rotation_target=32)
        time.sleep(min(150,max(0,remaining())))
    if remaining()<=0:
        score();report(tasks,"deadline");state("deadline");return
    verify_runtime()
    original_tasks={t["body_sha256"]:t for t in BASE["freeze"]()[0]}
    sealed=receipts(ORIGINAL/"checkpoint.sqlite3",ORIGINAL/"frozen.json")
    with closing(sqlite3.connect(HERE/"rotation.sqlite3")) as db, closing(sqlite3.connect(HERE/"original-backfill.sqlite3")) as backdb:
        for conn in (db,backdb):
            conn.execute("CREATE TABLE IF NOT EXISTS info(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS completions(prompt TEXT PRIMARY KEY,value TEXT NOT NULL)")
            conn.execute("INSERT OR IGNORE INTO info VALUES ('protocol',?)",(sha(HERE/"frozen.json"),));conn.commit()
        cached=receipts(HERE/"rotation.sqlite3",HERE/"frozen.json")
        backfilled=receipts(HERE/"original-backfill.sqlite3",HERE/"frozen.json")
        assert sealed.keys().isdisjoint(backfilled)
        attempts=0
        while len(cached)<32 and remaining()>0 and attempts<6:
            try:
                with server() as (url,pid):
                    for t in tasks:
                        h=t["body_sha256"]
                        if h in cached:continue
                        if remaining()<=0:break
                        oh=t["original_body_sha256"]
                        pairs=[(t,db,cached,"rotation")]
                        if oh not in sealed and oh not in backfilled:
                            pairs.insert(0,(original_tasks[oh],backdb,backfilled,"original_backfill"))
                        for task,conn,store,label in pairs:
                            if remaining()<=0:break
                            key=task["body_sha256"]
                            state("generating",order=label,completed=len(cached),server_pid=pid,qid=t["qid"])
                            started=time.monotonic();raw=api(url+"/v1/chat/completions",task["body"],timeout=1200)
                            choice=raw["choices"][0]
                            try:labels=list(BASE["jev"].OPTIONS[json.loads(choice["message"]["content"])["evidence_set"]])
                            except (ValueError,KeyError,TypeError):labels=[]
                            out=dict(body_sha256=key, labels=labels, indices=sorted(task["displayed_positions"][i-1] for i in labels) if labels else list(range(5)),
                                fallback=not labels, receipt=raw, seconds=time.monotonic()-started)
                            verified(task,out)
                            conn.execute("INSERT INTO completions VALUES (?,?)",(key,json.dumps(out)));conn.commit();store[key]=out
                            attempts=0
                        if h in cached and len(cached)%4==0:report(tasks,"running")
            except (OSError,RuntimeError,AssertionError,KeyError,ValueError) as err:
                attempts+=1;state("retrying",attempt=attempts,error=repr(err));time.sleep(min(5*attempts,max(0,remaining())))
        terminal="complete" if len(cached)==32 else "deadline" if remaining()<=0 else "blocked"
        report(tasks,terminal);score();state(terminal,completed=len(cached),target=32)


if __name__=="__main__":
    with (HERE/"worker.lock").open("ab+") as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        awake=ctypes.windll.kernel32.SetThreadExecutionState
        awake.argtypes=[ctypes.c_uint];awake.restype=ctypes.c_uint
        assert awake(0x80000001)
        try: main()
        finally: awake(0x80000000)
