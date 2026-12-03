"""Count literal reference availability and output formatting in frozen Gemma answers."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import string

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "followups" / "answer-results"
PUNCTUATION = str.maketrans("", "", string.punctuation)
CITATION = re.compile(r"(?:\[P\d+\]|\{P\d+\}|\(P\d+\))", re.I)


def normalized(text):
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(PUNCTUATION)).split())


def contains(text, references):
    return any(ref and f" {ref} " in f" {text} " for ref in references)


def inspect(dataset):
    folder = INPUTS / dataset
    plans = {p["question_id"]: p for p in json.loads((folder / "preparation.json").read_text(encoding="utf-8"))["plans"]}
    output = []
    for line in (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["arm"] == "filtered":
            continue
        plan = plans[row["question_id"]]
        evidence = {p["paragraph_id"] for p in row["context"]}
        planned = plan[row["arm"]]
        id_by_idx = {p["idx"]: p["paragraph_id"] for p in planned}
        complete = any(all(id_by_idx.get(i) in evidence for i in s) for s in plan["gold_sets"] if s)
        cited = {p["paragraph_id"] for p in row["citations"]}
        assert cited <= evidence
        cited_complete = any(all(id_by_idx.get(i) in cited for i in s) for s in plan["gold_sets"] if s)
        refs = {normalized(ref) for ref in row["references"]}
        pred = normalized(row["prediction"])
        exact = pred in refs
        assert exact == row["exact_match"]
        if row["arm"] == "gold":
            assert complete == row["gold_support_complete_in_context"]
        available = any(contains(normalized(p["text"]), refs) for p in row["context"])
        clean = normalized(CITATION.sub(" ", row["prediction"]))
        output.append(dict(dataset=dataset, question_id=row["question_id"], arm=row["arm"], complete=complete,
                           literal_in_context=available, exact=exact, abstained=row["insufficient"], cited_complete=cited_complete,
                           literal_in_prediction=contains(pred, refs), exact_after_citation_removal=clean in refs))
    assert len({(r["question_id"], r["arm"]) for r in output}) == len(output) == 200
    return output


if __name__ == "__main__":
    rows = [r for ds in ("musique", "qasper") for r in inspect(ds)]
    with (HERE / "reader_audit.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for row in rows:
        counts = summary.setdefault(row["dataset"] + "_" + row["arm"], Counter())
        counts["questions"] += 1
        counts["complete"] += row["complete"]
        counts["exact"] += row["exact"]
        counts["contains_ref_but_not_exact"] += row["literal_in_prediction"] and not row["exact"]
        counts["exact_after_citation_removal"] += row["exact_after_citation_removal"]
        if row["complete"] and not row["abstained"]:
            counts["answered_with_complete_evidence"] += 1
            counts["cited_complete_when_answered_with_complete_evidence"] += row["cited_complete"]
        if row["complete"] and row["literal_in_context"]:
            counts["complete_and_literal"] += 1
            counts["exact_when_complete_and_literal"] += row["exact"]
            counts["abstained_when_complete_and_literal"] += row["abstained"]
    print(json.dumps(summary, indent=2))
