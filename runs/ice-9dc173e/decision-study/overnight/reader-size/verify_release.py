"""Exercise release eligibility, SQLite receipt identity, and runtime-boundary handling."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from release import HERE, cutoff, key_digest, sha, upstream


def put(path, value):
    path.write_text(json.dumps(value),encoding="utf8")


def sql(path,protocol,keys):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE info(key TEXT PRIMARY KEY,value TEXT)")
        db.execute("INSERT INTO info VALUES('protocol',?)",(sha(protocol),))
        db.execute("CREATE TABLE completions(prompt TEXT PRIMARY KEY,value TEXT)")
        db.executemany("INSERT INTO completions VALUES(?,'{}')",[(h,) for h in keys])


def main():
    with TemporaryDirectory(dir=HERE) as t:
        local=Path(t)/"local-selector"
        fresh=Path(t)/"fresh-open"
        local.mkdir()
        fresh.mkdir()
        f=local/"frozen.json"
        put(f,dict(pin=1))
        sql(local/"checkpoint.sqlite3",f,["a","b","c","d","e"])
        m=dict(status="released-partial",released_utc=datetime.now(timezone.utc).isoformat(),
               stage="archived_local_selector",checkpoint_file="checkpoint.sqlite3",protocol_sha256=sha(f),
               receipt_count=5,balanced_questions=4,leftover_receipts=1,receipt_keyset_sha256=key_digest("abcde"))
        put(local/"released-partial.json",m)
        assert not upstream(local)
        put(local/"progress.json",dict(status="released-partial"))
        assert upstream(local)
        put(local/"released-partial.json",{**m,"receipt_count":4})
        try:
            upstream(local)
        except AssertionError:
            pass
        else:
            raise AssertionError("Accepted a checkpoint-count mismatch")
        f=fresh/"requests-frozen.json"
        put(f,dict(pin=2))
        fm=dict(status="released-partial",schema="fresh-open-released-partial-v1",stage="fresh_open",
                released_utc=m["released_utc"],no_live_server=True,eligible_questions=106,selector_target=106,
                frozen_sha256=sha(f),selector_receipts=0,reader_receipts=0,reader_planned_questions=0,
                reader_complete_blocks=0,selector_keyset_sha256=key_digest([]),reader_keyset_sha256=key_digest([]))
        put(fresh/"progress.json",dict(status="released-partial"))
        put(fresh/"released-partial.json",fm)
        assert upstream(fresh)
        plan=fresh/"answer-frozen.json"
        put(plan,dict(questions=2))
        tasks=[dict(qid=str(i//3),dataset="musique",prompt_hash=h) for i,h in enumerate("abcdef")]
        (fresh/"answer-tasks.jsonl").write_text("".join(json.dumps(r)+"\n" for r in tasks))
        sql(fresh/"answer.sqlite3",plan,"abcde")
        put(fresh/"released-partial.json",{**fm,"reader_receipts":5,"reader_keyset_sha256":key_digest("abcde"),
                                          "reader_planned_questions":2,"reader_complete_blocks":1})
        assert upstream(fresh)
    t=lambda m: datetime(2026,12,1,15,m,tzinfo=timezone.utc)
    assert not cutoff({},2,t(47)) and cutoff({},2,t(48))
    completed={(s,"1"):dict(origin="new",wall_seconds=3,completed_utc="1") for s in ("1.5B","3B")}
    assert not cutoff(completed,2,t(48)) and cutoff(completed,2,t(52))
    completed.update({(s,"2"):dict(origin="archived") for s in ("1.5B","3B")})
    assert not cutoff(completed,2,t(52))
    print("Verified stage fingerprints, committed receipt keys, three-arm prefixes, and the near-finish rule.")


if __name__=="__main__":
    main()
