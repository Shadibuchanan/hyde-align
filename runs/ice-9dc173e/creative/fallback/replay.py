"""Replay a fixed dense-first abstention fallback on the frozen Gemma answers."""
import hashlib
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
RUN = OUT.parent.parent
FOLLOW = RUN / "followups"
base = runpy.run_path(str(FOLLOW / "answer_control.py"))
score, scorer_digest = base["canonical"](RUN)
methods = ("bm25", "dense", "hyde")
metrics = ("f1", "exact_match")
all_rows = []
report = {"scorer_sha256": scorer_digest, "actual_new_model_calls": 0, "datasets": {}}

for dataset in ("musique", "qasper"):
    folder = OUT / "archive" / (dataset + "-answers")
    frozen = FOLLOW / "ice-inputs" / "runs" / (dataset + "-comparison-7417094")
    questions = base["indexed"](base["read"](frozen / "questions.jsonl"))
    assert len(questions) == 100
    digests = {}
    answers = {}
    for method in methods:
        path = folder / (method + ".jsonl")
        digests[method] = hashlib.sha256(path.read_bytes()).hexdigest()
        answers[method] = base["indexed"](base["read"](path))
        assert answers[method].keys() == questions.keys()
    assert (folder / "hyde.jsonl").read_bytes() == (
        frozen.parent / (dataset + "-answers") / "hyde.jsonl"
    ).read_bytes()
    verified = json.loads((RUN / (dataset + "-answers-verified.json")).read_text())
    retrieval_config = json.loads((folder / "retrieval_config.json").read_text())
    passage_calls = retrieval_config["methods"]["hyde"]["hyde"]["generation"]["passages"]
    rows = []
    for qid, question in questions.items():
        item = {"dataset": dataset, "question_id": qid}
        refs = answers["dense"][qid]["references"]
        nonempty_refs = [ref for ref in refs if score["normalize"](ref)]
        assert nonempty_refs, "every frozen question must retain a scoring reference"
        item["removed_empty_aliases"] = len(refs) - len(nonempty_refs)
        for method in methods:
            answer = answers[method][qid]
            assert answer["references"] == refs and answer["method"] == method
            assert answer["question"] == question["question"]
            try:
                parsed = json.loads(answer["raw_output"])
                invalid_json = False
            except json.JSONDecodeError:
                parsed = {"insufficient": True, "answer": ""}
                invalid_json = True
            abstained = parsed["insufficient"]
            prediction = "" if abstained else parsed["answer"]
            assert isinstance(abstained, bool) and abstained == answer["insufficient"]
            assert prediction == answer["prediction"] and bool(prediction.strip()) != abstained
            f1 = max(score["token_f1"](prediction, ref) for ref in refs)
            em = float(any(score["normalize"](prediction) == score["normalize"](ref) for ref in refs))
            assert math.isclose(f1, answer["f1"]) and em == answer["exact_match"]
            item[method] = dict(abstained=abstained, invalid_json=invalid_json, f1=f1, exact_match=em)
            item[method]["nonempty_alias_scores"] = {
                "f1": max(score["token_f1"](prediction, ref) for ref in nonempty_refs),
                "exact_match": float(any(score["normalize"](prediction) == score["normalize"](ref) for ref in nonempty_refs)),
            }
        item["attempted_fallback"] = item["dense"]["abstained"]
        item["selected"] = "hyde" if item["attempted_fallback"] and not item["hyde"]["abstained"] else "dense"
        item["fallback"] = item[item["selected"]]
        rows.append(item)
    summary = {"questions": len(rows), "sha256": digests, "methods": {}}
    sensitivity = {
        "questions_with_excluded_aliases": [r["question_id"] for r in rows if r["removed_empty_aliases"]],
        "excluded_alias_count": sum(r["removed_empty_aliases"] for r in rows),
        "methods": {},
    }
    summary["nonempty_normalized_references_sensitivity"] = sensitivity
    attempts = sum(r["attempted_fallback"] for r in rows)
    for method in (*methods, "fallback"):
        values = [r[method] for r in rows]
        attempts_here = attempts if method == "fallback" else 0
        generations = passage_calls * (len(rows) if method == "hyde" else attempts_here)
        answer_calls = len(rows) + attempts_here
        aggregate = {
            "f1": mean(v["f1"] for v in values),
            "exact_match": mean(v["exact_match"] for v in values),
            "abstentions": sum(v["abstained"] for v in values),
            "invalid_json_selected": sum(v["invalid_json"] for v in values),
            "answer_calls": answer_calls,
            "uncached_hyde_passage_calls": generations,
            "uncached_total_generative_calls": generations + answer_calls,
        }
        summary["methods"][method] = aggregate
        sensitivity["methods"][method] = {
            metric: mean(v["nonempty_alias_scores"][metric] for v in values) for metric in metrics
        }
        if method in methods:
            reference = verified[method]
            assert len(rows) == reference["count"]
            assert all(math.isclose(aggregate[m], reference[m]) for m in (*metrics, "abstentions"))
            assert aggregate["invalid_json_selected"] == reference["invalid_json"]
    rescued = [r for r in rows if r["selected"] == "hyde"]
    summary["routing"] = {
        "triggered": attempts,
        "triggered_by_invalid_json": sum(r["dense"]["invalid_json"] for r in rows),
        "returned_hyde_answer": len(rescued),
        "returned_hyde_answer_with_zero_f1": sum(r["hyde"]["f1"] == 0 for r in rescued),
        "both_abstained": attempts - len(rescued),
    }
    for reason, invalid in (("invalid_json", True), ("valid_insufficient", False)):
        group = [r for r in rows if r["attempted_fallback"] and r["dense"]["invalid_json"] == invalid]
        summary["routing"][reason] = {
            "attempts": len(group),
            "answered": sum(r["selected"] == "hyde" for r in group),
            "positive_f1": sum(r["fallback"]["f1"] > 0 for r in group),
            "dataset_f1_point_gain": 100 * sum(r["fallback"]["f1"] - r["dense"]["f1"] for r in group) / len(rows),
        }
    summary["fallback_paired_with"] = {}
    for method in methods:
        paired = {}
        for metric in metrics:
            delta = [r["fallback"][metric] - r[method][metric] for r in rows]
            counts = Counter("tie" if abs(x) < 1e-12 else "gain" if x > 0 else "loss" for x in delta)
            paired[metric] = {"mean_delta": mean(delta), **{k: counts[k] for k in ("gain", "loss", "tie")}}
        summary["fallback_paired_with"][method] = paired
    summary["unattainable_gold_reference_oracles"] = {}
    for choices in (("dense", "hyde"), methods):
        summary["unattainable_gold_reference_oracles"]["+".join(choices)] = {
            metric: mean(max(r[m][metric] for m in choices) for r in rows) for metric in metrics
        }
    report["datasets"][dataset] = summary
    all_rows.extend(rows)

(OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
with (OUT / "per_question.jsonl").open("w", encoding="utf8") as handle:
    for row in all_rows:
        handle.write(json.dumps(row) + "\n")
