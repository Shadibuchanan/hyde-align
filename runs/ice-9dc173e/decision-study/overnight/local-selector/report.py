"""Write the evidence report from the terminal balanced-block score and raw receipts."""
from collections import Counter
import json
from pathlib import Path
import sqlite3

HERE=Path(__file__).resolve().parent
summary=json.loads((HERE/"summary.json").read_bytes())
status=json.loads((HERE/"progress.json").read_bytes())
assert summary["status"]==status["status"] and status["status"] in ("complete","deadline","released-partial","blocked")
with sqlite3.connect((HERE/"checkpoint.sqlite3").resolve().as_uri()+"?mode=ro",uri=True) as db:
    receipts=[json.loads(s) for s, in db.execute("SELECT value FROM completions")]
assert len(receipts)==summary["responses"]
freq=Counter(tuple(r["labels"]) for r in receipts if not r["fallback"])
lines=["# Qwen as a five-paragraph selector","",
       f"The local Qwen2.5-1.5B-Instruct selector yielded {len(receipts)} of 240 planned receipts. Its terminal status is {summary['status']}. The evidence comparison covers {summary['scored_questions']} questions in {summary['balanced_blocks']} complete four-stratum rounds; {len(receipts)-summary['scored_questions']} additional receipts remain in the checkpoint.","",
       "| Cohort / dataset | Questions | Qwen complete | Retrieval first five | MS MARCO complete | Jev complete | Qwen / Jev mean recall |",
       "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
for group,v in summary["strata"].items():
    a=v["arms"];n=v["questions"]
    lines.append(f"| {group} | {n} | {round(n*a['qwen']['complete'])} | {round(n*a['first_five']['complete'])} | {round(n*a['cross_encoder']['complete'])} | {round(n*a['jev_map']['complete'])} | {100*a['qwen']['recall']:.2f}% / {100*a['jev_map']['recall']:.2f}% |")
lines.extend(["",f"Across all {len(receipts)} observed raw outputs, Qwen selected blinded display labels 1 through 5 on {freq[(1,2,3,4,5)]} questions. The decoder produced {len(freq)} distinct valid five-label answers. The number of fallback decisions was {sum(r['fallback'] for r in receipts)}. Display order was blinded and independent of retrieval rank. [Matched display-order control](../display-control/results.md).","",
              "Exact Qwen request payloads reuse the serialized question and displayed paragraphs from the original Jev requests. The primary metric credits complete coverage of any annotated support set. Each method used the same ten candidates and selected five. [Protocol](protocol.md), [paired intervals and position frequencies](summary.json), and [question-level evidence](per_question.jsonl)."])
if status["status"]=="released-partial":
    lines.extend(["","The worker released the server after sustained host contention. The prearranged review used time and receipt presence. Unfinished questions are absent from each arm's paired denominator. [Runtime amendment](runtime-amendment.md) and [release identity](released-partial.json)."])
(HERE/"results.md").write_bytes(("\n".join(lines)+"\n").encode())
print(status["status"],len(receipts),summary["scored_questions"],freq[(1,2,3,4,5)])
