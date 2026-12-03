"""Rank every source paragraph with BM25 and compare the three top-five selections."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hyde_align.retrieval import Candidate, RetrievalInput, bm25


def evaluate():
    pool_bytes = gzip.decompress((HERE / "pools.json.gz").read_bytes())
    final = ROOT / "results/final"
    observations = (final / "observations.jsonl").read_bytes()
    if hashlib.sha256(observations).hexdigest() != json.loads((final / "manifest.json").read_bytes())["observations_sha256"]:
        raise ValueError("The frozen dense, Jev or gold labels have changed")
    measured = {(r["dataset"], r["question_id"]): r for r in map(json.loads, observations.splitlines())}
    pool = json.loads(pool_bytes)
    detail = []
    scores = defaultdict(list)
    methods = ("bm25", "dense", "jev")
    for question in pool["questions"]:
        dataset, qid = question["dataset"], question["question_id"]
        row = measured.pop((dataset, qid))
        paragraphs = pool["documents"][question["document"]]
        candidates = tuple(Candidate(int(i), f"{question['document']}:p{i}", text) for i, text in paragraphs.items())
        query = RetrievalInput(qid, question["question"], candidates)
        ranked = bm25(query)
        selections = {
            "bm25": [i for i, _ in ranked[:5]],
            "dense": row["candidate_ids"][:5],
            "jev": row["selected_ids"]["jev"],
        }
        available = {p.idx for p in candidates}
        if not set(row["candidate_ids"]).issubset(available) or row["selected_ids"]["first5"] != selections["dense"]:
            raise ValueError(f"Inconsistent dense ranking: {qid}")
        support = [set(group) for group in row["gold_sets"]]
        if not support or not all(group and group <= available for group in support):
            raise ValueError(f"Invalid gold evidence: {qid}")
        result = dict(dataset=dataset, question_id=qid, candidate_count=len(candidates))
        for method in methods:
            chosen = set(selections[method])
            if len(chosen) != 5 or not chosen <= available:
                raise ValueError(f"Invalid top five for {method}: {qid}")
            recall = max(len(chosen & group) / len(group) for group in support)
            result[method] = dict(ids=selections[method], recall=recall, complete=int(recall == 1))
        scores[dataset].append(result)
        detail.append(result)
    if measured or {ds: len(rows) for ds, rows in scores.items()} != {"musique": 60, "qasper": 60}:
        raise ValueError("Incomplete matched cohort")
    summary = {}
    for dataset, rows in scores.items():
        counts = [r["candidate_count"] for r in rows]
        summary[dataset] = {
            "questions": len(rows), "pool_size_min": min(counts), "pool_size_max": max(counts),
            "pool_size_mean": mean(counts),
            "methods": {m: {"recall_at_5": mean(r[m]["recall"] for r in rows),
                            "complete_at_5_count": sum(r[m]["complete"] for r in rows)} for m in methods},
        }
    return detail, dict(full_pool_sha256=hashlib.sha256(pool_bytes).hexdigest(), datasets=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    output = parser.parse_args().output
    detail, summary = evaluate()
    output.mkdir(parents=True, exist_ok=True)
    (output / "per_question.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in detail).encode())
    (output / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps(summary["datasets"], indent=2))
