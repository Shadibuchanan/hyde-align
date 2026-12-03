"""Verify the paired score files and render the follow-up experiment report."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import string
import sys

ROOT = Path(__file__).resolve().parent
NAMES = {"musique": "MuSiQue", "qasper": "QASPER"}


def tokens(text):
    return re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(
        str.maketrans("", "", string.punctuation))).split()


def verify_file(folder, report):
    rows = [json.loads(s) for s in (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {(r["arm"], r["question_id"]): r for r in rows}
    plans = {p["question_id"]: p for p in json.loads((folder / "preparation.json").read_text())["plans"]}
    assert len(plans) == 100 and len(by) == len(rows) == 300 and report["complete"]
    for arm in ("raw", "filtered", "gold"):
        group = [by[arm, q] for q in plans]
        for row in group:
            pred = tokens(row["prediction"])
            assert row["prediction"] == ("" if row["insufficient"] else row["answer"])
            refs = [tokens(r) for r in row["references"]]
            fs = []
            for ref in refs:
                n = sum((Counter(pred) & Counter(ref)).values())
                fs.append(2 * n / (len(pred) + len(ref)) if n else 0.0)
            assert math.isclose(row["f1"], max(fs), abs_tol=1e-12) and row["exact_match"] == (pred in refs)
            ctx = "\n\n".join(f"[P{i}] {p['title'] or ''}\n{p['text']}" for i, p in enumerate(row["context"], 1))
            assert hashlib.sha256(ctx.encode()).hexdigest() == row["context_sha256"]
            if arm == "gold":
                plan_ids = [v["paragraph_id"] for v in plans[row["question_id"]]["gold"]]
                seen = [v["paragraph_id"] for v in row["context"]]
                assert plan_ids[:len(seen)] == seen
                assert row["gold_support_complete_in_context"] == (plan_ids == seen)
        for metric in ("exact_match", "f1", "insufficient"):
            assert math.isclose(statistics.mean(r[metric] for r in group), report["arms"][arm][metric], abs_tol=1e-12)
    for arm in ("filtered", "gold"):
        gains = {q for q in plans if by[arm,q]["exact_match"] > by["raw",q]["exact_match"]}
        losses = {q for q in plans if by[arm,q]["exact_match"] < by["raw",q]["exact_match"]}
        summary = report["paired"][arm + "_vs_raw"]
        assert gains == set(summary["em_gains"]) and losses == set(summary["em_losses"])
    return sum(by["gold",q]["gold_support_complete_in_context"] for q in plans)


def render(require_complete):
    random = json.loads((ROOT / "random-control-results/summary.json").read_text())
    assert random["status"] == "complete" and random["questions"] == 100 and random["seeds"] == 1000
    metric = random["metrics"]["complete_support@10"]
    at_least = metric["random_greater_than_judge"] + metric["random_equal_judge"]
    trials = json.loads((ROOT / "random-control-results/per_question.json").read_text())
    selectable = sum(len(row["choices"]) > 1 for row in trials)
    lines = ["# HyDE answer and passage-selection controls", "",
             "All comparisons use the original frozen training samples. The 500-question development sets are reserved for a separate evaluation.", "",
             "## Final answers", "",
             "Gemma 3 4B answers each question with raw HyDE evidence, filtered HyDE evidence, and the annotated evidence alone. Identical raw and filtered prompts share an answer. Changed prompts get paired fresh answers using the pinned model and vLLM settings.", ""]
    reports = []
    for dataset, label in NAMES.items():
        folder = ROOT / "answer-results" / dataset
        path = folder / "summary.json"
        if not path.exists():
            if require_complete:
                raise RuntimeError(f"{label} has no completed answer summary")
            continue
        report = json.loads(path.read_text())
        complete_gold = verify_file(folder, report)
        reports.append((label, report, complete_gold))
    if reports:
        lines += ["| Dataset | Evidence | Exact matches / 100 | Token F1 | Abstentions | Invalid JSON |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for label, report, _ in reports:
            for arm, values in report["arms"].items():
                lines.append(f"| {label} | {arm} | {round(100*values['exact_match'])} | {values['f1']:.2%} | {round(100*values['insufficient'])} | {values['invalid_json']} |")
        for label, report, gold in reports:
            pair = report["paired"]["filtered_vs_raw"]
            lines += ["", f"On {label}, filtering changed the packed prompt for {pair['changed_contexts']} questions. Exact matches gained: {len(pair['em_gains'])}. Exact matches lost: {len(pair['em_losses'])}. The gold-only prompt contained a complete annotated evidence set for {gold}/100 questions."]
            drift = report["fresh_raw_vs_saved_raw"]
            if drift["questions"]:
                lines.append(f"Repeating the same raw prompt on the new GPU for {drift['questions']} questions produced {len(drift['em_gains'])} exact-match gains and {len(drift['em_losses'])} losses versus the archived raw answers.")
        lines += ["", "An exact match means the answer matches at least one accepted reference after lowercasing and removing punctuation, English articles, and extra whitespace. Token F1 gives partial credit for overlapping words. Invalid model responses count as abstentions."]
        if len(reports) == 2:
            lines += ["", "In the archived baseline, MiniLM retrieved evidence directly from each question. Gemma scored 9/100 exact matches and 12.71% token F1 on MuSiQue, and 19/100 exact matches and 33.22% token F1 on QASPER. The earlier run used the same question sets and a different GPU. [Baseline results](../full-results.md)",
                      "", "One MuSiQue question asks when West Virginia joined the Union. With the annotated evidence, Gemma answered “West Virginia was admitted to the Union on June 20, 1863.” The reference is “June 20, 1863”. The date is correct, but the extra words cost the exact match."]
    if len(reports) < 2:
        lines += ["", "The remaining answer comparisons are pending on PACE ICE."]
    lines += ["", "For QASPER questions with multiple evidence annotations, the gold condition uses the first eligible annotation. All gold paragraphs use document order and the original context budget.", "",
              "## Matched random passage removal", "",
              f"On 100 MuSiQue questions, the judge recovered a complete evidence set in the top ten for {metric['judge']:.0%} of questions. The exact expectation for random selection was {metric['exact_random_mean']:.0%}. Of 1,000 random trials, {at_least} matched or exceeded the judge. The central 95% of random trials spanned {metric['seeded_random_quantiles']['p2.5']:.0%} to {metric['seeded_random_quantiles']['p97.5']:.0%}.", "",
              f"For each question the control keeps exactly as many generated passages as the judge did. Only {selectable}/100 questions allow a choice of which passages to retain. Both methods use the original question when every passage is removed. The control reproduced all 100 raw and filtered reference rankings before measuring random subsets."]
    destination = ROOT / "results.md"
    partial = destination.with_suffix(".tmp")
    partial.write_text("\n".join(lines) + "\n", encoding="utf-8")
    partial.replace(destination)


if __name__ == "__main__":
    render("--require-complete" in sys.argv)
