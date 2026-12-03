"""Check cross-study denominators, paired scores, immutable inputs and raw response counts."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE/path).read_bytes())


def lines(path):
    return [json.loads(line) for line in (HERE/path).read_bytes().splitlines()]


def count(path,table):
    assert table in {"completions","answers","selectors"}
    with closing(sqlite3.connect((HERE/path).as_uri()+"?mode=ro",uri=True)) as db:
        assert db.execute("pragma quick_check").fetchone()==("ok",)
        return db.execute("select count(*) from "+table).fetchone()[0]


def main():
    counts={}
    for stage,path,table in (
        ("core_and_all_ten","second-reader/checkpoint.sqlite3","completions"),
        ("multihop_reader","hop-reader/checkpoint.sqlite3","completions"),
        ("open_selector","local-selector/checkpoint.sqlite3","completions"),
        ("fresh_primary_selector","fresh-open/selector.sqlite3","completions"),
        ("fresh_primary_reader","fresh-open/answer.sqlite3","completions"),
        ("fresh_recovery_selector","fresh-open/recovery/checkpoint.sqlite3","selectors"),
        ("fresh_recovery_reader","fresh-open/recovery/checkpoint.sqlite3","answers"),
        ("reader_size_all","reader-size/checkpoint.sqlite3","completions"),
        ("rotations","display-control/rotation.sqlite3","completions"),
        ("rating_control","rating-control/checkpoint.sqlite3","completions")):
        counts[stage]=count(path,table)
    sz=load("reader-size/summary.json")
    assert sz["status"]=="complete" and sz["observed_arm_outcomes"]==480
    reuse=sz["physical_by_origin"]["1.5B/archived"]
    assert sum(sz["physical_by_origin"].values())==counts["reader_size_all"]
    counts["reader_size_new"]=counts.pop("reader_size_all")-reuse
    assert counts["fresh_primary_selector"]+counts["fresh_recovery_selector"]==106
    assert counts["open_selector"]==240 and counts["rotations"]==32 and counts["rating_control"]==64
    assert counts["core_and_all_ten"]==load("second-reader/progress.json")["completed_prompts"]==927
    assert counts["multihop_reader"]==load("hop-reader/summary.json")["fresh_physical_completions"]==117
    comparisons={}
    for model in ("rerank","bge"):
        by_key={(r["cohort"],r["dataset"],r["qid"]):r for r in lines(model+"/per_question.jsonl")}
        assert len(by_key)==240
        comparisons[model]=by_key
    assert comparisons["rerank"].keys()==comparisons["bge"].keys()
    for key,a in comparisons["rerank"].items():
        b=comparisons["bge"][key]
        assert a["group"]==b["group"] and a["jev"]==b["jev"] and a["first"]==b["first"]
    s=load("student/fresh-summary.json")
    assert len(s["excluded"])==1 and s["excluded"][0]["candidate_count"]==7
    assert sum(row["n"] for row in s["datasets"].values())==106
    assert load("student/confirmation-summary.json")["weights_sha256"]==s["weights_sha256"]
    hashes={}
    for path in ["plan.md","rerank/summary.json","bge/summary.json","core-results.json",
                 "reader-size/summary.json","student/weights.json","student/fresh-summary.json",
                 "decision/evidence_summary.json","call-gate/summary.json","expand/summary.json",
                 "fresh-open/frozen.json","fresh-open/answer-summary.json","fresh-open/recovery/summary.json",
                 "display-control/rotation-summary.json","rating-control/summary.json"]:
        hashes[path]=hashlib.sha256((HERE/path).read_bytes()).hexdigest()
    manifest=dict(new_local_response_counts=counts,total_new_local_responses=sum(counts.values()),
                  size_responses_reused=reuse,earlier_hosted_jev_decisions=240,
                  local_jev_evaluation_questions=240,fresh_open_policy_eligible_questions=106,
                  hashes_sha256=hashes)
    (HERE/"verification.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in manifest.items() if k!="hashes_sha256"}))


if __name__=="__main__":
    main()
