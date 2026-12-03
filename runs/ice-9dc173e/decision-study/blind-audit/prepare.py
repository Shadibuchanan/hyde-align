"""Blind all recovered-evidence questions and the two original reader outcomes."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


cases, key = [], []
for ds in ("musique", "qasper"):
    context = {r["question_id"]:r for r in read(STUDY / f"validation/{ds}.jsonl")}
    for pair in read(STUDY / "dev-reader/7431973/per_question.jsonl"):
        if pair["dataset"] != ds or pair["first_five"]["complete_evidence"] or not pair["panel_five"]["complete_evidence"]:
            continue
        qid = pair["question_id"]
        source = context[qid]
        paragraphs = {p["paragraph_id"]:p for p in source["context"]}
        for arm in ("first_five","panel_five"):
            answer = pair[arm]
            alias = hashlib.sha256(f"blind-audit-7118/{qid}/{arm}".encode()).hexdigest()[:12]
            cases.append(dict(case=alias, question=source["question"], references=source["references"],
                              prediction=answer["prediction"], evidence=[{k:paragraphs[i][k] for k in ("title","text")}
                              for i in answer["paragraph_ids"]]))
            key.append(dict(case=alias, dataset=ds, question_id=qid, arm=arm,
                            f1=answer["f1"], exact_match=answer["exact_match"]))
assert len({r["case"] for r in cases})==len(cases)==40
for name, records in (("cases",cases),("key",key)):
    (HERE/f"{name}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in sorted(records,key=lambda x:x["case"])),encoding="utf-8")
