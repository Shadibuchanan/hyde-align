"""Verify predecessor release evidence and decide bounded resource handoffs."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from design import HERE, sha

EARLIEST=datetime.fromisoformat("2026-12-01T15:48:00+00:00")
NEAR_FINISH=datetime.fromisoformat("2026-12-01T15:52:00+00:00")


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def key_digest(keys):
    return sha256("".join(k+"\n" for k in sorted(keys)).encode()).hexdigest()


def checkpoint_keys(path, freeze):
    if not path.is_file():
        return set()
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)) as db:
        assert db.execute("PRAGMA quick_check").fetchone()[0]=="ok"
        assert dict(db.execute("SELECT * FROM info"))["protocol"]==sha(freeze)
        return {r[0] for r in db.execute("SELECT prompt FROM completions")}


def upstream(folder):
    state=read(folder/"progress.json")
    if state.get("status")=="complete":
        if folder.name=="local-selector":
            return state.get("responses")==240
        answer=read(folder/"answer-summary.json")
        return bool(answer.get("planned_question_blocks")) and answer.get("status")=="complete" and (
            answer.get("completed_question_blocks")==answer["planned_question_blocks"])
    if state.get("status")!="released-partial":
        return False
    m=read(folder/"released-partial.json")
    if not m:
        return False
    assert m["status"]==state["status"]
    stamp=datetime.fromisoformat(m["released_utc"])
    assert stamp.tzinfo and stamp<=datetime.now(timezone.utc)
    if folder.name=="local-selector":
        frozen=folder/"frozen.json"
        assert m["stage"]=="archived_local_selector" and m["checkpoint_file"]=="checkpoint.sqlite3"
        assert m["protocol_sha256"]==sha(frozen)
        keys=checkpoint_keys(folder/"checkpoint.sqlite3",frozen)
        assert len(keys)==m["receipt_count"]<=240 and m["receipt_keyset_sha256"]==key_digest(keys)
        assert (m["balanced_questions"],m["leftover_receipts"])==(len(keys)//4*4,len(keys)%4)
        return True
    frozen=folder/"requests-frozen.json"
    assert m["schema"]=="fresh-open-released-partial-v1" and m["stage"]=="fresh_open" and m["no_live_server"] is True
    assert m["frozen_sha256"]==sha(frozen)
    assert m["selector_target"]==m["eligible_questions"]==106
    selector=checkpoint_keys(folder/"selector.sqlite3",frozen)
    reader=checkpoint_keys(folder/"answer.sqlite3",folder/"answer-frozen.json")
    assert m["selector_receipts"]==len(selector)<=106 and m["selector_keyset_sha256"]==key_digest(selector)
    assert m["reader_receipts"]==len(reader) and m["reader_keyset_sha256"]==key_digest(reader)
    plan=read(folder/"answer-frozen.json")
    assert m["reader_planned_questions"]==plan.get("questions",0)
    manifest=folder/"answer-tasks.jsonl"
    tasks=[json.loads(line) for line in manifest.read_bytes().splitlines()] if manifest.is_file() else []
    assert len(tasks)==3*m["reader_planned_questions"]
    prefix=0
    for i in range(0,len(tasks),3):
        block=tasks[i:i+3]
        assert len({(t["dataset"],t["qid"]) for t in block})==1
        if any(t["prompt_hash"] not in reader for t in block):
            break
        prefix+=1
    assert m["reader_complete_blocks"]==prefix
    return True


def cutoff(completed, target, at=None):
    at=at or datetime.now(timezone.utc)
    if at<EARLIEST or len(completed)==2*target:
        return False
    if at>=NEAR_FINISH:
        return True
    entries=list(completed.items())
    counts=Counter(size for (size,_),_ in entries)
    estimated=0
    # A missing reader history cannot justify delaying the final rotation.
    for size in ("3B","1.5B"):
        missing=target-counts[size]
        if not missing:
            continue
        fresh=sorted(((v["completed_utc"],v["wall_seconds"]) for (s,_),v in entries
                      if s==size and v.get("origin")=="new"))[-12:]
        if not fresh:
            return True
        durations=sorted(max(1.0,v) for _,v in fresh)
        estimated+=missing*durations[int(.75*(len(durations)-1))]
    return estimated>(NEAR_FINISH-at).total_seconds()


def marker(completed,summary,expected,reason,endpoint_check):
    if endpoint_check():
        raise RuntimeError("Cannot release while a prior study reader server is alive")
    physical=len(completed)
    with closing(sqlite3.connect((HERE/"checkpoint.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
        assert dict(db.execute("SELECT * FROM info"))["protocol"]==sha(HERE/"frozen.json")
        assert {(s,h) for s,h in db.execute("SELECT size,prompt FROM completions")}==set(completed)
    assert summary["physical_receipts"]==physical<expected
    return dict(schema="reader-size-released-partial-v1",stage="reader_size",status="released-partial",reason=reason,
                released_utc=datetime.now(timezone.utc).isoformat(),frozen_sha256=sha(HERE/"frozen.json"),
                protocol_sha256=sha(HERE/"protocol.md"),physical_receipts=physical,physical_target=expected,
                balanced_pairs_by_size={s:{ds:v[s]["balanced_pairs"] for ds,v in summary["strata"].items()}
                                        for s in ("3B","1.5B","interaction")},
                receipt_keyset_sha256=key_digest([s+"/"+h for s,h in completed]),no_live_server=True)
