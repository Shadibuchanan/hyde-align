"""Queue local subset selection behind all higher-priority Qwen requests."""
from collections import Counter, defaultdict
from contextlib import closing
import ctypes
from datetime import datetime, timezone
import json
import msvcrt
import os
import sqlite3
from statistics import median
import time
from pathlib import Path

import numpy as np

from design import CORE, HERE, MODEL, freeze, jev, save, sha
from worker import DEADLINE, api, remaining, server, verify_runtime

RELEASE_AT = datetime.fromisoformat("2026-12-01T10:00:00+00:00").timestamp()


def contention_release(completed, last_success):
    clock = time.time()
    if clock < RELEASE_AT or len(completed) == 240:
        return False
    if len(completed) >= 228 and clock < RELEASE_AT + 900:
        return False
    recent = list(completed.values())[-8:]
    return (clock-last_success >= 600 or
            (len(recent)==8 and median(r["seconds"] for r in recent) >= 60))


def release_marker(completed):
    from hashlib import sha256
    keys="".join(h+"\n" for h in sorted(completed)).encode()
    save(HERE/"released-partial.json", dict(stage="archived_local_selector",status="released-partial",
        protocol_sha256=sha(HERE/"frozen.json"),checkpoint_file="checkpoint.sqlite3",receipt_count=len(completed),
        balanced_questions=4*(len(completed)//4),leftover_receipts=len(completed)%4,
        receipt_keyset_sha256=sha256(keys).hexdigest(),released_utc=datetime.now(timezone.utc).isoformat()))


def preserve_scheduling_exception(child):
    import psutil
    history = HERE.parent/"runtime-health/scheduling.jsonl"
    if not history.exists() or not any(json.loads(s)["changed"] for s in history.read_bytes().splitlines()):
        return
    proc=psutil.Process(child.pid)
    cmd=proc.cmdline()
    binary=HERE.parent/"second-reader/assets/llama/llama-server.exe"
    weights=HERE.parent/"second-reader/assets"/MODEL
    assert proc.ppid()==os.getpid() and Path(proc.exe())==binary and Path(cmd[cmd.index("-m")+1])==weights
    assert all(cmd[cmd.index(flag)+1]==value for flag,value in {"-t":"4","-tb":"4","--host":"127.0.0.1"}.items())
    assert proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS
    proc.nice(psutil.NORMAL_PRIORITY_CLASS)
    assert proc.nice()==psutil.NORMAL_PRIORITY_CLASS
    with (HERE/"scheduling-restarts.jsonl").open("a",encoding="utf8") as handle:
        handle.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),pid=proc.pid,parent=os.getpid(),
                                    prior="BelowNormal",after="Normal",reason="resume measured scheduling exception"))+"\n")


def readiness():
    progress = CORE / "progress.json"
    if not progress.exists():
        return False
    status = json.loads(progress.read_bytes())
    if status["status"] != "complete":
        return False
    assert status["completed_prompts"] == status["planned_prompts"] == 927 and status["completed_question_blocks"] == 240
    hopdb = HERE.parent / "hop-reader/checkpoint.sqlite3"
    with closing(sqlite3.connect(hopdb.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("SELECT count(*) FROM completions").fetchone()[0] == 117
    # The core worker exits its server context before writing terminal status.
    return True


def summarize(tasks, gold, completed, status):
    groups = defaultdict(list)
    scored = []
    prefix = 0
    for t in tasks:
        if t["body_sha256"] not in completed:
            break
        prefix += 1
    assert len(completed) == prefix
    for t in tasks[:(prefix // 4) * 4]:
        h = t["body_sha256"]
        resp = completed[h]
        k = (t["cohort"], t["dataset"], t["qid"])
        record = gold[k]
        ids = record["source_ids"]
        labels = [set(g) for g in record["gold_sets"]]
        arms = {}
        for name, indices in dict(qwen=resp["indices"], **{s:record[s] for s in ("jev_map","cross_encoder","first_five")}).items():
            retrieved = {ids[i] for i in indices}
            recall = max(len(retrieved & g) / len(g) for g in labels)
            arms[name] = {"complete": int(recall == 1), "recall": recall}
        r = dict(cohort=k[0], dataset=k[1], qid=k[2], group=record["group"], indices=resp["indices"], fallback=resp["fallback"],
                 displayed_labels=resp["labels"], arms=arms, prompt_tokens=resp["receipt"]["usage"]["prompt_tokens"],
                 completion_tokens=resp["receipt"]["usage"]["completion_tokens"])
        scored.append(r)
        groups[k[:2]].append(r)
    summary = dict(status=status, responses=len(completed), balanced_blocks=prefix//4, scored_questions=len(scored), strata={})
    for (c, ds), rs in groups.items():
        n = len(rs)
        arms = {a: {m: sum(r["arms"][a][m] for r in rs)/n for m in ("complete","recall")} for a in rs[0]["arms"]}
        pairs = {}
        gs, inv = np.unique([r["group"] for r in rs], return_inverse=True)
        final = status in ("complete","deadline","blocked","released-partial")
        draws = np.random.default_rng(9137).integers(len(gs), size=(20000,len(gs))) if final and len(gs) >= 2 else None
        for a in ("jev_map", "cross_encoder", "first_five"):
            pair = pairs["qwen_minus_" + a] = {}
            for m in ("complete", "recall"):
                diff = np.array([r["arms"]["qwen"][m] - r["arms"][a][m] for r in rs])
                v = pair[m] = dict(delta=diff.mean(), gains=int(sum(diff>0)), losses=int(sum(diff<0)))
                if draws is not None:
                    boot = np.bincount(inv,weights=diff)[draws].sum(axis=1) / np.bincount(inv)[draws].sum(axis=1)
                    v["ci95"] = np.quantile(boot,[.025,.975]).tolist()
        summary["strata"][c + "/" + ds] = dict(questions=n, arms=arms, paired=pairs, fallbacks=sum(r["fallback"] for r in rs),
            unique_label_subsets=len({tuple(r["displayed_labels"]) for r in rs if not r["fallback"]}),
            selected_display_label_counts=dict(Counter(x for r in rs for x in r["displayed_labels"])),
            selected_retrieval_position_counts=dict(Counter(x for r in rs for x in r["indices"])),
            mean_prompt_tokens=np.mean([r["prompt_tokens"] for r in rs]), mean_completion_tokens=np.mean([r["completion_tokens"] for r in rs]))
    save(HERE / "per_question.jsonl", scored)
    save(HERE / "summary.json", summary)


def status(state, count=0, **extra):
    save(HERE / "progress.json", dict(status=state, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(),
        deadline_utc=DEADLINE, responses=count, target=240, balanced_blocks=count//4, **extra))


def main():
    tasks, gold = freeze()
    while remaining() > 0 and not readiness():
        status("queued_after_reader")
        time.sleep(min(45, max(0, remaining())))
    if remaining() <= 0:
        prior = {}
        path = HERE / "checkpoint.sqlite3"
        if path.exists():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                assert dict(db.execute("SELECT * FROM info"))["protocol"] == sha(HERE/"frozen.json")
                prior = {h:json.loads(s) for h,s in db.execute("SELECT * FROM completions")}
        final = "complete" if len(prior) == 240 else "deadline"
        status(final,len(prior))
        summarize(tasks, gold, prior, final)
        return
    verify_runtime()
    with closing(sqlite3.connect(HERE / "checkpoint.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS info (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS completions (prompt TEXT PRIMARY KEY,value TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO info VALUES ('protocol',?)",(sha(HERE/"frozen.json"),))
        db.commit()
        assert dict(db.execute("SELECT * FROM info"))["protocol"] == sha(HERE/"frozen.json")
        completed = {h:json.loads(s) for h,s in db.execute("SELECT * FROM completions")}
        failures = 0
        last_success=(HERE/"checkpoint.sqlite3").stat().st_mtime
        released=(HERE/"released-partial.json").exists()
        while not released and remaining() > 0 and len(completed) < 240 and failures < 6:
            if contention_release(completed,last_success):
                released=True
                break
            try:
                with server(on_spawn=preserve_scheduling_exception) as (url, pid):
                    for t in tasks:
                        if remaining() <= 0:
                            break
                        if contention_release(completed,last_success):
                            released=True
                            break
                        h = t["body_sha256"]
                        if h in completed:
                            continue
                        status("generating",len(completed), current=t["qid"], server_pid=pid)
                        start = time.monotonic()
                        # Under host contention an otherwise valid prompt can exceed six minutes.
                        # Bound a slow request at the review time so later studies can obtain pairs.
                        wall=time.time()
                        next_check=RELEASE_AT-wall if wall<RELEASE_AT else 1200
                        if wall>=RELEASE_AT and len(completed)>=228 and wall<RELEASE_AT+900:
                            next_check=RELEASE_AT+900-wall
                        receipt = api(url + "/v1/chat/completions", t["body"], timeout=max(1,min(1200,next_check)))
                        choice = receipt["choices"][0]
                        assert receipt["model"] == MODEL and choice["finish_reason"] in ("stop","length")
                        try:
                            picked = json.loads(choice["message"]["content"])["evidence_set"]
                            selected = list(jev.OPTIONS[picked])
                        except (KeyError, TypeError, ValueError):
                            selected = []
                        indices = sorted(t["displayed_positions"][i-1] for i in selected) if selected else list(range(5))
                        out = dict(body_sha256=h, labels=selected, indices=indices, fallback=not selected,
                                   receipt=receipt, seconds=time.monotonic()-start)
                        db.execute("INSERT INTO completions VALUES (?,?)", (h,json.dumps(out)))
                        db.commit()
                        completed[h]=out
                        last_success=time.time()
                        failures = 0
                        if len(completed) % 4 == 0:
                            summarize(tasks,gold,completed,"running")
            except (OSError, RuntimeError, TimeoutError, ValueError, AssertionError, KeyError) as err:
                failures += 1
                status("retrying",len(completed),error=str(err),consecutive_failures=failures)
                time.sleep(min(max(0,remaining()),5*failures))
        final = "complete" if len(completed) == 240 else "released-partial" if released else "deadline" if remaining() <= 0 else "blocked"
        summarize(tasks, gold, completed, final)
        if final=="released-partial":
            release_marker(completed)
        status(final,len(completed))


if __name__ == "__main__":
    with (HERE / "worker.lock").open("ab+") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        keep_awake=ctypes.windll.kernel32.SetThreadExecutionState
        keep_awake.argtypes=[ctypes.c_uint]
        keep_awake.restype=ctypes.c_uint
        assert keep_awake(0x80000001)
        try:
            main()
        finally:
            keep_awake(0x80000000)
