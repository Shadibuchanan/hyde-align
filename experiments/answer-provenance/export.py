"""Extract the saved Qwen responses and the passages actually sent to each reader."""
import argparse
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_rows(path, rows):
    path.write_bytes(b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows))


def export(study, output):
    primary = study / "overnight/reader-size"
    papers = json.loads((study / "validation/qasper-dev-v0.3.json").read_bytes())
    questions = {(dataset, r["question_id"]): r for dataset in ("musique", "qasper")
                 for r in read_rows(study / "confirmation-inputs" / (dataset + ".jsonl"))}
    catalog = {}
    requests = []
    with sqlite3.connect((primary / "checkpoint.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db:
        completions = {(size, prompt): json.loads(raw) for size, prompt, raw in
                       db.execute("SELECT size, prompt, raw FROM completions")}
    for task in read_rows(primary / "tasks.jsonl"):
        dataset, question_id = task["dataset"], task["qid"]
        q = questions[dataset, question_id]
        offered = [q["context"][i] for i in task["indices"]]
        assert [p["paragraph_id"] for p in offered] == task["paragraph_ids"]
        for p in offered:
            source = dict(paragraph_id=p["paragraph_id"], source_index=p["idx"], text=p["text"],
                          document=q.get("paper_id", p["title"]), section_or_title=p["title"])
            if dataset == "qasper":
                source["paper_title"] = papers[q["paper_id"]]["title"]
            assert catalog.setdefault(p["paragraph_id"], source) == source
        raw = {}
        for size in ("1.5B", "3B"):
            response = completions[size, task["prompt_hash"]]
            assert response["prompt_hash"] == task["prompt_hash"]
            raw[size] = response["receipt"]["choices"][0]["message"]["content"]
        requests.append(dict(dataset=dataset, question_id=question_id, question=q["question"],
                             selector=task["arm"], prompt_sha256=task["prompt_hash"],
                             offered=task["paragraph_ids"], raw=raw))
    assert len(questions) == 120 and len(requests) == 240 and len(completions) == 468
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "sources.jsonl", [catalog[k] for k in sorted(catalog)])
    write_rows(output / "responses.jsonl", sorted(requests, key=lambda r: (r["dataset"], r["question_id"], r["selector"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Archived runs/ice-9dc173e/decision-study directory")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    export(args.study, args.output)
