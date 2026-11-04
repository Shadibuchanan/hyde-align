"""Portable experiment files and human-readable tables."""

import json


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def results_table(summary):
    if summary["status"] != "complete":
        return "INCOMPLETE: diagnostic scores only; fix failures and rerun the frozen manifest.\n"
    lines = [f"Subset: {summary['subset_name']}. Scores are fractions; macro-average over selected questions.", "",
             "| Method | Questions | Recall@5 | Recall@10 | Complete-support@5 | Complete-support@10 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in summary["methods"].items():
        lines.append(f"| {name} | {row['count']} | {row['recall@5']:.6f} | {row['recall@10']:.6f} | "
                     f"{row['complete_support@5']:.6f} | {row['complete_support@10']:.6f} |")
    if "per_answer_type" in summary:
        lines.extend(["", "The candidates are the paper paragraphs and captions; scores use the best matching evidence annotation.", ""])
    else:
        lines.extend(["", "Candidate Recall@20 = 1.0 is a supplied-context integrity ceiling, not evidence of retrieval quality.",
                      "The full manifest estimates the specified hop mixture, not the release's natural hop distribution.", ""])
    return "\n".join(lines)
