"""Read-only independent replay for admission after every predecessor exits."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"fresh-open/recovery"))
import fill

def load(p):
    return json.loads(p.read_bytes())

def connection(p):
    return sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True)

def main():
    status=load(fill.OUT/"progress.json")
    if status["status"]!="complete" or not fill.handoff.no_server():
        return 2
    assert fill.gate()[0]
    assert status["selector_receipts"]==status["complete_reader_blocks"]==42
    core=load(root/"second-reader/progress.json")
    assert core["status"]=="complete" and core["completed_question_blocks"]==240 and core["completed_prompts"]==927
    for name,table,expected in (("second-reader","completions",927),("hop-reader","completions",117),("local-selector","completions",240)):
        with closing(connection(root/name/"checkpoint.sqlite3")) as db:
            assert db.execute("select count(*) from "+table).fetchone()[0]==expected
    with closing(connection(fill.OUT/"checkpoint.sqlite3")) as db:
        assert dict(db.execute("select * from info"))["protocol"]==fill.identity()
        selected=fill.cached(db,"selectors"); answered=fill.cached(db,"answers")
    tasks,examples,old,config,scorer,bge,student=fill.inputs()
    assert set(selected)=={t["body_sha256"] for t in tasks[64:]}
    wanted=set()
    for t in tasks[64:]:
        s=selected[t["body_sha256"]]
        decoded=fill.parse_selection(t,s["receipt"],old)
        assert all(s[k]==v for k,v in decoded.items())
        for req in fill.reader_tasks(t,examples[t["dataset"],t["qid"]],s["indices"],bge,student,scorer):
            h=req["prompt_hash"];wanted.add(h)
            fill.verify_answer(req,answered[h],config,scorer)
    assert set(answered)==wanted and status["physical_reader_receipts"]==len(wanted)
    if not fill.handoff.no_server():
        return 2
    pin=root/"rating-control/frozen.json"
    fill.write(root/"rating-control/admission.json",dict(verified_utc=fill.now().isoformat(),rating_frozen_sha256=fill.digest(pin),
        suffix_frozen_sha256=fill.identity(),suffix_selector_receipts=len(selected),suffix_reader_questions=42,suffix_answer_arms=126,
        suffix_unique_answers=len(wanted),prefix_reader_questions=64,size_receipts=468,rotation_receipts=32,
        core_unique_answers=927,hop_unique_answers=117,archived_local_selections=240,prior_study_server_exited=True))
    print("Verified 42 suffix selectors, 126 answer arms,",len(wanted),"physical answer receipts, and prior server exit.")
    return 0

if __name__=="__main__":
    sys.exit(main())
