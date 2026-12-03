"""Resolve prompt-local citations and audit the saved answers against the confirmation set."""
import argparse
import csv
import hashlib
import json
import re
import string
from collections import defaultdict
from pathlib import Path

from export import HERE, read_rows, write_rows

FINAL = HERE.parents[1] / "results/final"
INSTRUCTIONS = {
    "musique": "Answer using just the paragraphs below. Keep it short. In citations, put the labels of the paragraphs that back up your answer.",
    "qasper": "Answer using just the paragraphs below. Keep it short, and for yes/no questions say Yes or No. In citations, put the labels of the paragraphs that back up your answer.",
}


def check_prompt(request, catalog):
    passages = [catalog[pid] for pid in request["offered"]]
    blocks = [f"[P{i}] {p['section_or_title'] or ''}\n{p['text']}" for i, p in enumerate(passages, 1)]
    prompt = (INSTRUCTIONS[request["dataset"]] +
              " If they do not give enough information to answer, set insufficient to true.\n\n" +
              "\n\n".join(blocks) + "\n\nQuestion: " + request["question"])
    if hashlib.sha256(prompt.encode()).hexdigest() != request["prompt_sha256"]:
        raise ValueError(f"Prompt hash mismatch for {request['question_id']}")


def resolve_answer(raw, offered, catalog, gold_sets):
    """Keep strict P1..P5 and [P1]..[P5] labels, with no inferred source substitutions."""
    try:
        body = json.loads(raw)
    except (TypeError, ValueError):
        body = None
    if not (isinstance(body, dict) and isinstance(body.get("answer"), str) and
            isinstance(body.get("citations"), list) and isinstance(body.get("insufficient"), bool)):
        return dict(status="invalid_output", prediction="", emitted_labels=[], cited=[], invalid_labels=[],
                    complete_support=False, source_linked_answer=None)
    prediction = "" if body["insufficient"] else body["answer"]
    status = "abstained" if body["insufficient"] else ("answered" if prediction.strip() else "empty_answer")
    cited, invalid = [], []
    for label in body["citations"]:
        match = re.fullmatch(r"P([1-5])|\[P([1-5])\]", label.strip()) if isinstance(label, str) else None
        if not match:
            invalid.append(label)
            continue
        pid = offered[int(match.group(1) or match.group(2)) - 1]
        if pid not in cited:
            cited.append(pid)
    indices = {catalog[pid]["source_index"] for pid in cited}
    complete = status == "answered" and any(set(group) <= indices for group in gold_sets)
    linked = None
    if status == "answered" and cited and not invalid:
        linked = dict(answer=prediction, sources=[
            dict(paragraph_id=pid, document=catalog[pid]["document"]) for pid in cited
        ])
    return dict(status=status, prediction=prediction, emitted_labels=body["citations"], cited=cited,
                invalid_labels=invalid, complete_support=complete, source_linked_answer=linked)


def replay(output):
    catalog = {r["paragraph_id"]: r for r in read_rows(HERE / "sources.jsonl")}
    observations = {(r["dataset"], r["question_id"]): r for r in read_rows(FINAL / "observations.jsonl")}
    with (FINAL / "confirmation.csv").open(encoding="utf8", newline="") as file:
        scores = {(r["dataset"], r["question_id"]): r for r in csv.DictReader(file)}
    rows, groups = [], defaultdict(list)
    for request in read_rows(HERE / "responses.jsonl"):
        key = (request["dataset"], request["question_id"])
        selector, offered = request["selector"], request["offered"]
        # Withholding becomes an empty prediction. All references retain at least one scored token.
        for reference in observations[key]["references"]:
            stripped = reference.lower().translate(str.maketrans("", "", string.punctuation))
            assert re.sub(r"\b(a|an|the)\b", " ", stripped).strip()
        assert len(set(offered)) == 5
        assert [catalog[pid]["source_index"] for pid in offered] == observations[key]["selected_ids"][selector]
        check_prompt(request, catalog)
        for size, raw in request["raw"].items():
            resolved = resolve_answer(raw, offered, catalog, observations[key]["gold_sets"])
            assert resolved["prediction"] == observations[key]["predictions"][size + "/" + selector]
            row = dict(dataset=key[0], question_id=key[1], reader=size, selector=selector,
                       prompt_sha256=request["prompt_sha256"], **resolved,
                       exact_match=int(scores[key][f"{size}_{selector}_exact_match"]),
                       f1=float(scores[key][f"{size}_{selector}_f1"]))
            rows.append(row)
            groups[key[0], size, selector].append(row)
    assert len({(r["dataset"], r["question_id"], r["reader"], r["selector"]) for r in rows}) == 480
    summary = {}
    for group, sample in sorted(groups.items()):
        assert len(sample) == 60
        answered = [r for r in sample if r["status"] == "answered"]
        linked = [r for r in answered if r["source_linked_answer"]]
        summary["/".join(group)] = dict(questions=len(sample), answered=len(answered),
            abstained=sum(r["status"] == "abstained" for r in sample),
            invalid_output=sum(r["status"] == "invalid_output" for r in sample),
            empty_answer=sum(r["status"] == "empty_answer" for r in sample),
            answered_without_any_resolved_citation=sum(not r["cited"] for r in answered),
            answered_with_invalid_label=sum(bool(r["invalid_labels"]) for r in answered),
            source_linked=len(linked), cited_complete_support=sum(r["complete_support"] for r in answered),
            exact_and_complete=sum(r["exact_match"] and r["complete_support"] for r in answered),
            raw_exact=sum(r["exact_match"] for r in sample),
            linked_exact=sum(r["exact_match"] for r in linked),
            raw_mean_f1=sum(r["f1"] for r in sample)/len(sample),
            linked_mean_f1=sum(r["f1"] for r in linked)/len(sample),
            linked_complete_support=sum(r["complete_support"] for r in linked))
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "answers.jsonl", rows)
    (output / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    replay(parser.parse_args().output)
