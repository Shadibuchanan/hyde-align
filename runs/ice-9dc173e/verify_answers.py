"""Check saved answer scores, including abstentions and schema failure counts."""
import json
from collections import Counter
from pathlib import Path
import re
import statistics
import string
import sys


def words(text):
    return re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(
        str.maketrans("", "", string.punctuation))).split()


def scores(pred, ref):
    hits = sum((Counter(pred) & Counter(ref)).values())
    return (2 * hits / (len(pred) + len(ref)) if hits else 0.0, float(pred == ref))


def verify(folder, manifest):
    summary = json.loads((folder / "summary.json").read_text())
    expected = json.loads(manifest.read_text())["selected_ids"]
    assert set(summary) == {"bm25", "dense", "hyde"}
    result = {}
    for method, metrics in summary.items():
        rows = [json.loads(line) for line in (folder / f"{method}.jsonl").read_text().splitlines()]
        assert [r["question_id"] for r in rows] == expected and len(set(expected)) == 100
        invalid = 0
        for row in rows:
            assert row["method"] == method
            assert row["prediction"] == ("" if row["insufficient"] else row["answer"])
            try:
                parsed = json.loads(row["raw_output"])
                assert parsed["answer"] == row["answer"] and parsed["insufficient"] == row["insufficient"]
            except json.JSONDecodeError:
                invalid += 1
                assert row["insufficient"] and row["prediction"] == ""
            per_ref = [scores(words(row["prediction"]), words(r)) for r in row["references"]]
            assert abs(row["f1"] - max(x[0] for x in per_ref)) < 1e-10
            assert row["exact_match"] == max(x[1] for x in per_ref)
        for key in ("f1", "exact_match"):
            assert abs(metrics[key] - statistics.mean(r[key] for r in rows)) < 1e-10
        result[method] = {"count": len(rows), "f1": metrics["f1"], "exact_match": metrics["exact_match"],
                          "invalid_json": invalid, "abstentions": sum(r["insufficient"] for r in rows)}
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
