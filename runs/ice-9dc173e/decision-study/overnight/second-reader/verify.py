"""Audit stored requests and responses against the frozen plan and archived prompts."""
from collections import Counter
from contextlib import closing
import json
import sqlite3

from experiment import CORE, HERE, MODEL, STUDY, ac, plan


def verify():
    tasks, config, scorer = plan()
    lookup = {(r["cohort"], r["dataset"], r["qid"], r["arm"]): r for r in tasks}
    checks = Counter()
    anchors = [
        ("dev", STUDY / "dev-reader/7431973/per_question.jsonl", [("first_five", "first_five")]),
        ("confirmation", STUDY / "confirmation/results/reader/per_question.jsonl", [
            ("first_five", "first_five"), ("selected_five", "jev_map")]),
    ]
    for cohort, path, arms in anchors:
        for row in ac.read(path):
            for archived, current in arms:
                task = lookup[cohort, row["dataset"], row["question_id"], current]
                assert row[archived]["prompt_sha256"] == task["prompt_hash"]
                assert row[archived]["paragraph_ids"] == task["paragraph_ids"]
                checks["matched_archived_prompt_and_ids"] += 1
    assert checks["matched_archived_prompt_and_ids"] == 360
    path = HERE / "checkpoint.sqlite3"
    if path.exists():
        prompts = {r["prompt_hash"]: r for r in tasks}
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            assert db.execute("pragma integrity_check").fetchone()[0] == "ok"
            for h, data in db.execute("SELECT * FROM completions"):
                d = json.loads(data)
                task = prompts[h]
                assert h == d["prompt_hash"] == ac.sha(task["prompt"])
                raw = d["receipt"]
                assert raw["model"] == MODEL
                parsed, bad = ac.parse_output(raw["choices"][0]["message"]["content"])
                prediction = "" if parsed["insufficient"] else parsed["answer"]
                expected = ac.score(prediction, task["refs"], scorer)
                assert all(d["score"][k] == v for k, v in expected.items())
                assert d["score"]["prediction"] == prediction and d["score"]["invalid_json"] == bad
                assert d["score"]["prompt_tokens"] == raw["usage"]["prompt_tokens"]
                checks["recomputed_completion_score"] += 1
    print(json.dumps(dict(checks), indent=2))


if __name__ == "__main__":
    verify()
