"""Compare switching evidence to retrying dense on the same previously unanswered questions."""
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "followups"))
import answer_control as ac


def replay(dataset, job):
    dense = ac.indexed(ac.read(HERE / f"fallback/archive/{dataset}-answers/dense.jsonl"))
    if dataset == "musique":
        fresh = ac.read(HERE / f"short-answer/{job}/per_question.jsonl")
        arms = {a: {r["question_id"]: r[a + "_original"] for r in fresh} for a in ["dense", "hyde"]}
    else:
        out = HERE / f"fusion-answers/{job}"
        arms = {"dense": ac.indexed(ac.read(out / "dense_retries.jsonl")),
                "hyde": ac.indexed([r for r in ac.read(out / "answers.jsonl") if r["arm"] == "raw"])}
        for q, row in arms["dense"].items():
            assert row["context_sha256"] == ac.sha(ac.context_bytes(dense[q]["context"]))
    missed = {q for q, r in dense.items() if r["insufficient"]}
    assert len(missed) == (42 if dataset == "musique" else 12)
    code, _ = ac.canonical(HERE)
    result = {"initial_abstentions": len(missed), "methods": {}}
    for arm, fresh in arms.items():
        assert missed <= set(fresh)
        used = {q: fresh[q] if q in missed and not fresh[q]["insufficient"] else r for q, r in dense.items()}
        for q, r in used.items():
            assert all(abs(r[k] - v) < 1e-12 for k, v in ac.score(r["prediction"], dense[q]["references"], code).items())
        result["methods"][arm] = {"returned": sum(not used[q]["insufficient"] for q in missed),
                                  **{m: mean(float(r[m]) for r in used.values()) for m in ("exact_match", "f1", "insufficient")}}
    return result


if __name__ == "__main__":
    results = {d: replay(d, sys.argv[1]) for d in ("musique", "qasper")}
    (HERE / "retry_control.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
