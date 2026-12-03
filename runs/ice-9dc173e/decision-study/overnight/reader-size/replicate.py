"""Wait for the upstream reader queue, then run deadline-bounded paired reader blocks."""
from contextlib import closing, contextmanager
import json
import msvcrt
import os
from functools import cache
import socket
import sqlite3
import subprocess
import sys
from threading import Event, Thread, Timer
import time
from uuid import uuid4

import psutil
import win32api
import win32con
import win32job

from assets import SHA, WEIGHTS as BIG_FILE
from design import CORE, HERE, WEIGHTS, freeze, persist, sha
from outcomes import raw_score, summarize
from processes import servers
from release import cutoff, marker, read, upstream
from worker import api, remaining, now, verify_runtime, SERVER_ARGS, ASSETS


def report_state(status, **attrs):
    persist(HERE/"progress.json",dict(status=status,pid=os.getpid(),updated_utc=now(),
            gate_revision="verified-stage-release-v1",deadline_utc="2026-12-01T16:04:00+00:00",**attrs))


def queued_reason():
    checks=[("second-reader/progress.json","completed_question_blocks",240),
            ("hop-reader/summary.json","complete_four_arm_prefix",60)]
    for name, count, expected in checks:
        path=HERE.parent/name
        state=json.loads(path.read_bytes()) if path.exists() else {}
        if state.get("status")!="complete" or state.get(count)!=expected:
            return name
    stages=[HERE.parent/"local-selector", HERE.parent/"fresh-open"]
    for stage in stages:
        if read(stage/"progress.json").get("status") not in ("complete","released-partial"):
            return stage.name+"/progress.json"
    for stage in stages:
        if not upstream(stage):
            return stage.name+" release proof"
    if not BIG_FILE.is_file():
        return "3B weight verification"
    if servers():
        return "upstream study server exit"
    return None


@contextmanager
def server(size,release_due):
    assert remaining()>0 and queued_reason() is None
    binary=next((ASSETS/"llama").rglob("llama-server.exe"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    args=SERVER_ARGS.copy()
    args[args.index("--alias")+1]=WEIGHTS[size]
    model_file=BIG_FILE if size=="3B" else ASSETS/WEIGHTS[size]
    url=f"http://127.0.0.1:{port}"
    job=win32job.CreateJobObject(None,"hyde-reader-size-"+uuid4().hex)
    limits=win32job.QueryInformationJobObject(job,win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job,win32job.JobObjectExtendedLimitInformation,limits)
    with (HERE/"server.log").open("ab") as log:
        proc=subprocess.Popen([str(binary),"-m",str(model_file),"--port",str(port),*args],cwd=binary.parent,
            stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        def stop():
            if proc.poll() is None:
                proc.terminate()
        timer=Timer(max(0,remaining()),stop)
        timer.daemon=True
        timer.start()
        done=Event()
        busy=Event()
        def monitor_boundary():
            sample=None
            promoted=False
            while not done.wait(5):
                if release_due():
                    stop()
                    return
                if not busy.is_set() or promoted:
                    sample=None
                    continue
                try:
                    own=psutil.Process(proc.pid)
                    cpu=sum(own.cpu_times()[:2])
                    if sample is None:
                        sample=(time.monotonic(),cpu)
                        continue
                    elapsed=time.monotonic()-sample[0]
                    if elapsed<60:
                        continue
                    used=cpu-sample[1]
                    sample=(time.monotonic(),cpu)
                    if used/elapsed>=.25 or own.nice()!=psutil.BELOW_NORMAL_PRIORITY_CLASS:
                        continue
                    argv=own.cmdline()
                    if (own.ppid()!=os.getpid() or not os.path.samefile(own.exe(),binary)
                        or not os.path.samefile(argv[argv.index("-m")+1],model_file)
                        or any(int(argv[argv.index(flag)+1])>4 for flag in ("-t","-tb"))):
                        continue
                    own.nice(psutil.NORMAL_PRIORITY_CLASS)
                    promoted=True
                    with (HERE/"priority-events.jsonl").open("a",encoding="utf8") as log_event:
                        log_event.write(json.dumps(dict(utc=now(),size=size,pid=proc.pid,
                            previous="BelowNormal",current="Normal",wall_seconds=elapsed,cpu_seconds=used))+"\n")
                except (psutil.NoSuchProcess,psutil.AccessDenied,OSError,ValueError,IndexError):
                    pass
        watch=Thread(target=monitor_boundary,daemon=True)
        watch.start()
        try:
            with closing(win32api.OpenProcess(win32con.PROCESS_SET_QUOTA|win32con.PROCESS_TERMINATE,False,proc.pid)) as handle:
                win32job.AssignProcessToJobObject(job,handle)
            for _ in range(150):
                if proc.poll() is not None or remaining()<=0:
                    raise RuntimeError(f"Local {size} server exited during startup")
                try:
                    if api(url+"/health",timeout=3).get("status")=="ok":
                        break
                except (OSError,RuntimeError):
                    pass
                time.sleep(min(1,max(0,remaining())))
            else:
                raise TimeoutError(f"{size} backend not ready")
            assert WEIGHTS[size] in {m["id"] for m in api(url+"/v1/models")["data"]}
            yield url,proc.pid,busy
        finally:
            done.set()
            timer.cancel()
            stop()
            job.Close()
            proc.wait(timeout=15)


def load(db):
    return {(size,h):json.loads(v) for size,h,v in db.execute("SELECT size,prompt,raw FROM completions")}


def store(db,size,h,item):
    db.execute("INSERT INTO completions VALUES(?,?,?)",(size,h,json.dumps(item)))
    db.commit()


@cache
def verify_assets():
    verify_runtime()
    assert sha(BIG_FILE)==SHA


def import_small(tasks, db, completed, code):
    path=CORE/"checkpoint.sqlite3"
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as source:
        assert dict(source.execute("SELECT * FROM info"))["protocol"]==sha(CORE/"protocol.json")
        assert source.execute("pragma integrity_check").fetchone()[0]=="ok"
        for task in tasks:
            h=task["prompt_hash"]
            if ("1.5B",h) in completed:
                continue
            prior=source.execute("SELECT value FROM completions WHERE prompt=?",(h,)).fetchone()
            if not prior:
                assert task["arm"]!="jev","Missing original Jev receipt despite completed upstream queue"
                continue
            prior=json.loads(prior[0])
            item=dict(origin="archived",prompt_hash=h,receipt=prior["receipt"],completed_utc=prior["completed_utc"])
            assert prior["prompt_hash"]==h
            score=raw_score(task,"1.5B",item,code)
            assert all(prior["score"][k]==v for k,v in score.items())
            store(db,"1.5B",h,item)
            completed["1.5B",h]=item


def run():
    while not (HERE.parent/"bge/summary.json").is_file() and remaining()>0:
        report_state("waiting",reason="BGE evidence results")
        time.sleep(min(30,max(0,remaining())))
    if not (HERE.parent/"bge/summary.json").exists():
        report_state("deadline",planned_questions=120,completed_questions=0,reason="BGE evidence unavailable")
        return
    tasks,config,code=freeze()
    unique={}
    for t in tasks:
        prior=unique.setdefault(t["prompt_hash"],t)
        assert all(prior[k]==t[k] for k in ("dataset","qid","refs","indices","prompt"))
    with closing(sqlite3.connect(HERE/"checkpoint.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS info (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS completions (size TEXT, prompt TEXT, raw TEXT NOT NULL, PRIMARY KEY(size,prompt))")
        db.execute("INSERT OR IGNORE INTO info VALUES('protocol',?)",(sha(HERE/"frozen.json"),))
        db.commit()
        assert dict(db.execute("SELECT * FROM info"))["protocol"]==sha(HERE/"frozen.json")
        completed=load(db)
        assert all(size in WEIGHTS and h in unique for size,h in completed)
        for (size,h),receipt in completed.items():
            raw_score(unique[h],size,receipt,code)
        if (HERE/"released-partial.json").is_file():
            m=read(HERE/"released-partial.json")
            assert m["status"]=="released-partial" and m["frozen_sha256"]==sha(HERE/"frozen.json")
            assert m["physical_receipts"]==len(completed) and m["physical_target"]==2*len(unique)
            summarize(tasks,completed,code,"released-partial")
            report_state("released-partial",verified_receipts=len(completed),target=2*len(unique),released_utc=m["released_utc"])
            return
        if len(completed)==len(unique)*2:
            summarize(tasks,completed,code,"complete")
            report_state("complete",verified_receipts=len(completed),target=len(unique)*2)
            return
        original=read(CORE/"progress.json")
        if original.get("status")=="complete" and original.get("completed_question_blocks")==240:
            import_small(tasks,db,completed,code)
        summarize(tasks,completed,code,"waiting")
        while remaining()>0:
            reason=queued_reason()
            if not reason:
                break
            report_state("waiting",reason=reason,verified_receipts=len(completed))
            time.sleep(min(40,max(0,remaining())))
        if remaining()<=0:
            summarize(tasks,completed,code,"deadline")
            report_state("deadline",reason="upstream queue or deadline",verified_receipts=len(completed))
            return
        import_small(tasks,db,completed,code)
        def release_due():
            return cutoff(completed,len(unique))
        def publish_partial():
            report=summarize(tasks,completed,code,"released-partial")
            m=marker(completed,report,2*len(unique),"Preserve the final rotation window under the receipt-based time estimate",servers)
            persist(HERE/"released-partial.json",m)
            report_state("released-partial",verified_receipts=len(completed),target=2*len(unique),released_utc=m["released_utc"])
        if release_due():
            publish_partial()
            return
        verify_assets()
        for block in range(12):
            for size in WEIGHTS:
                if release_due():
                    publish_partial()
                    return
                work=[t for t in tasks if t["block"]==block and (size,t["prompt_hash"]) not in completed]
                if not work or remaining()<=0:
                    continue
                with server(size,release_due) as (url,pid,busy):
                    for t in work:
                        if release_due():
                            break
                        h=t["prompt_hash"]
                        if (size,h) in completed or remaining()<=0:
                            continue
                        report_state("generating",size=size,block=block,server_pid=pid,rank=t["rank"],qid=t["qid"],
                                     dataset=t["dataset"],arm=t["arm"],verified_receipts=len(completed))
                        body=dict(model=WEIGHTS[size],seed=9137,temperature=0,max_tokens=256,
                                  messages=[dict(role="user",content=t["prompt"])],
                                  response_format={"type":"json_schema","json_schema":{"name":"answer","schema":config["schema"]}})
                        started=time.monotonic()
                        busy.set()
                        try:
                            raw=api(url+"/v1/chat/completions",body,timeout=360)
                        except (OSError,RuntimeError):
                            if release_due():
                                break
                            raise
                        finally:
                            busy.clear()
                        item=dict(origin="new",prompt_hash=h,receipt=raw,completed_utc=now(),wall_seconds=time.monotonic()-started)
                        raw_score(t,size,item,code)
                        store(db,size,h,item)
                        completed[size,h]=item
                        print(now(),size,len(completed),"distinct receipts",flush=True)
                summarize(tasks,completed,code,"running")
        if release_due():
            publish_partial()
            return
        state="complete" if len(completed)==len(unique)*2 else "deadline"
        assert state=="complete" or remaining()<=0
        summarize(tasks,completed,code,state)
        report_state(state,verified_receipts=len(completed),target=len(unique)*2)


def main():
    if "--report" in sys.argv:
        tasks,_,code=freeze()
        with closing(sqlite3.connect((HERE/"checkpoint.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
            assert dict(db.execute("SELECT * FROM info"))["protocol"]==sha(HERE/"frozen.json")
            data=load(db)
        state=("complete" if len(data)==2*len({t["prompt_hash"] for t in tasks}) else
               "released-partial" if (HERE/"released-partial.json").is_file() else "deadline" if remaining()<=0 else "partial")
        summarize(tasks,data,code,state)
        return
    with (HERE/"worker.lock").open("ab+") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for retry in range(8):
            try:
                run()
                return
            except Exception as err:
                report_state("retrying",attempt=retry+1,error=repr(err))
                print(now(),repr(err),flush=True)
                if remaining()<=0:
                    run()
                    return
                if retry==7:
                    report_state("blocked",attempt=retry+1,error=repr(err))
                    raise
                time.sleep(min(45,5*(retry+1),max(0,remaining())))


if __name__=="__main__":
    main()
