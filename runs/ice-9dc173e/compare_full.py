"""Verify a paired HyDE comparison and save its per-question evidence."""
import argparse
import json
from pathlib import Path

from verify_retrieval import read_lines, verify


def scored(folder):
    summary = verify(folder)
    assert summary["questions"] == 100
    rows = {
        row["question_id"]: row["metrics"] for row in read_lines(folder / "per_question.jsonl")
        if row["method"] == "hyde"
    }
    return summary["methods"]["hyde"], rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "filtered", "judgments", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    raw_summary, raw = scored(args.raw)
    filtered_summary, filtered = scored(args.filtered)
    assert list(raw) == list(filtered)
    generated = read_lines(args.judgments / "hyde.jsonl")
    assert [row["question_id"] for row in generated] == list(raw)
    judge = json.loads((args.judgments / "summary.json").read_text())
    assert judge["complete"] and judge["questions"] == len(raw)
    metrics = {}
    for key, before in raw_summary.items():
        if key == "count":
            continue
        deltas = [filtered[q][key] - raw[q][key] for q in raw]
        metrics[key] = dict(raw=before, filtered=filtered_summary[key],
                            delta=filtered_summary[key] - before,
                            improved=sum(x > 1e-10 for x in deltas),
                            worsened=sum(x < -1e-10 for x in deltas),
                            tied=sum(abs(x) <= 1e-10 for x in deltas))
    evidence = dict(questions=len(raw), raw_run=str(args.raw), filtered_run=str(args.filtered),
                    decisions=judge["decisions"], fallback=judge["questions_using_question_fallback"],
                    input_tokens=judge["input_tokens"], output_tokens=judge["output_tokens"],
                    metrics=metrics)
    args.output.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
