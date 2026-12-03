"""Count-matched deletion control. Run from the PACE project root.

python runs/ice-9dc173e/followups/random_control.py --output runs/random-control

Uses existing generations, judgments, and retrieval artifacts. No generation or
judge API calls. Requires the pinned project dense extras and MiniLM weights.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import statistics
import sys

import numpy as np


PINNED_DENSE_SHA256 = "10bd2a0b5708fa2a42dae4e8974b9def671dc72f2949b7f5f8557279f3c5f8af"
TOLERANCE = 1e-10


@dataclass(frozen=True)
class Question:
    identifier: str
    query: object
    passages: tuple[str, ...]
    retained: tuple[int, ...]
    gold: frozenset[int]
    raw_reference: dict
    filtered_reference: dict


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def indexed(rows):
    result = {row["question_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate question IDs")
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def score_choice(passage_vectors, candidate_vectors, candidate_ids, retained, fallback):
    target = passage_vectors[list(retained)].mean(axis=0) if retained else fallback
    norm = np.linalg.norm(target)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("zero or invalid aggregate passage vector")
    scores = candidate_vectors @ (target / norm)
    return sorted(zip(candidate_ids, map(float, scores)), key=lambda item: (-item[1], item[0]))


def metrics(order, gold):
    values = {}
    for cutoff in (5, 10):
        top = order[:cutoff]
        values[f"recall@{cutoff}"] = len(gold.intersection(top)) / len(gold)
        values[f"complete_support@{cutoff}"] = float(gold.issubset(top))
        dcg = sum(1 / math.log2(i + 2) for i, idx in enumerate(top) if idx in gold)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(cutoff, len(gold))))
        values[f"ndcg@{cutoff}"] = dcg / ideal
    return values


def check_reference(result, reference):
    actual_order = [idx for idx, _ in result]
    saved = reference["ranking"]
    saved_order = [item["idx"] for item in saved]
    measured = metrics(actual_order, reference["gold"])
    metric_matches = all(math.isclose(measured[key], value, rel_tol=0, abs_tol=TOLERANCE)
                         for key, value in reference["metrics"].items())
    saved_metrics = metrics(saved_order, reference["gold"])
    if not all(math.isclose(saved_metrics[key], value, rel_tol=0, abs_tol=TOLERANCE)
               for key, value in reference["metrics"].items()):
        raise ValueError("saved ranking does not reproduce its saved metrics")
    if {idx for idx, _ in result} != {item["idx"] for item in saved}:
        raise ValueError("reference candidate IDs differ")
    saved_scores = {item["idx"]: item["score"] for item in saved}
    return {"ranking_match": actual_order == saved_order, "metrics_match": metric_matches,
            "max_score_error": max(abs(score - saved_scores[idx]) for idx, score in result)}


def load_questions(source, judgments, comparison, expected_count=100):
    from hyde_align.retrieval import Candidate, RetrievalInput

    raw_folder, filtered_folder = Path(comparison["raw_run"]), Path(comparison["filtered_run"])
    raw_summary, filtered_summary = (read_json(folder / "summary.json") for folder in (raw_folder, filtered_folder))
    ids = raw_summary["evaluation_ids"]
    if (len(ids) != expected_count or len(set(ids)) != len(ids)
            or filtered_summary["evaluation_ids"] != ids or comparison["questions"] != len(ids)):
        raise ValueError("comparison must contain exactly the frozen evaluation IDs in order")
    for folder, summary in ((raw_folder, raw_summary), (filtered_folder, filtered_summary)):
        if summary["status"] != "complete" or read_json(folder / "failures.json"):
            raise ValueError(f"incomplete reference run {folder}")
        if read_json(folder / "manifest.json")["selected_ids"] != ids:
            raise ValueError("reference run differs from frozen 100-question manifest")
    generated = indexed(read_lines(source / "hyde.jsonl"))
    filtered = indexed(read_lines(judgments / "hyde.jsonl"))
    if set(generated) != set(ids) or set(filtered) != set(ids):
        raise ValueError("generation or judge IDs differ from frozen IDs")
    decisions = {}
    decision_counts = Counter()
    for row in read_lines(judgments / "decisions.jsonl"):
        pair = (row["question_id"], row["passage_index"])
        if pair in decisions or row["decision"] not in ("kept", "kept_uncertain", "kept_unjudged", "dropped"):
            raise ValueError("duplicate or unknown judge decision")
        decisions[pair] = row["decision"]
        decision_counts[row["decision"]] += 1
    if dict(decision_counts) != comparison["decisions"]:
        raise ValueError("decision counts differ from comparison")
    refs = []
    for folder in (raw_folder, filtered_folder):
        rows = indexed([row for row in read_lines(folder / "per_question.jsonl") if row["method"] == "hyde"])
        orders = indexed([row for row in read_lines(folder / "rankings.jsonl") if row["method"] == "hyde"])
        if set(rows) != set(ids) or set(orders) != set(ids):
            raise ValueError("missing reference rows")
        refs.append({qid: {"gold": frozenset(rows[qid]["gold_support_idxs"]),
                           "metrics": rows[qid]["metrics"], "ranking": orders[qid]["ranking"]} for qid in ids})
    candidates = defaultdict(list)
    for row in read_lines(raw_folder / "candidates.jsonl"):
        if hashlib.sha256(row["text"].encode()).hexdigest() != row["text_sha256"]:
            raise ValueError("candidate text checksum mismatch")
        candidates[row["question_id"]].append(Candidate(row["idx"], row["paragraph_id"], row["text"]))
    output = []
    expected_pairs = set()
    for qid in ids:
        row = generated[qid]
        passages = tuple(row["passages"])
        active = [i for i, text in enumerate(passages) if text.strip()]
        expected_pairs.update((qid, i) for i in active)
        retained = tuple(i for i in active if decisions.get((qid, i)) != "dropped")
        if any((qid, i) not in decisions for i in active):
            raise ValueError("missing passage decision")
        if filtered[qid]["question"] != row["question"] or filtered[qid]["passages"] != [passages[i] for i in retained]:
            raise ValueError("filtered passages do not match saved decisions")
        candidate_ids = [candidate.idx for candidate in candidates[qid]]
        if len(set(candidate_ids)) != len(candidate_ids) or set(candidate_ids) != {r["idx"] for r in refs[0][qid]["ranking"]}:
            raise ValueError("duplicate or missing candidates")
        if refs[0][qid]["gold"] != refs[1][qid]["gold"] or not refs[0][qid]["gold"]:
            raise ValueError("reference gold sets differ or are empty")
        query = RetrievalInput(qid, row["question"], tuple(candidates[qid]))
        output.append(Question(qid, query, passages, retained, refs[0][qid]["gold"], refs[0][qid], refs[1][qid]))
    if set(decisions) != expected_pairs:
        raise ValueError("decisions include unexpected passages")
    if sum(not question.retained for question in output) != comparison["fallback"]:
        raise ValueError("fallback count differs from comparison")
    return output


def evaluate_question(question, retriever):
    active = tuple(i for i, text in enumerate(question.passages) if text.strip())
    texts = [(f"hyde:{question.identifier}:h{i}", question.passages[i]) for i in active]
    texts += [(candidate.paragraph_id, candidate.text) for candidate in question.query.candidates]
    vectors = retriever._vectors(question.query, texts)
    passage_vectors, candidate_vectors = vectors[:len(active)], vectors[len(active):]
    fallback = None
    if not question.retained or not active:
        fallback = retriever._vectors(question.query, [(f"hyde:{question.identifier}:h0", question.query.question)])[0]
    position = {original: i for i, original in enumerate(active)}
    def retrieve(chosen):
        return score_choice(passage_vectors, candidate_vectors, [c.idx for c in question.query.candidates],
                            tuple(position[i] for i in chosen), fallback)
    raw, filtered = retrieve(active), retrieve(question.retained)
    reproduction = {"question_id": question.identifier, "raw": check_reference(raw, question.raw_reference),
                    "filtered": check_reference(filtered, question.filtered_reference)}
    possibilities = []
    for chosen in combinations(active, len(question.retained)):
        result = retrieve(chosen)
        possibilities.append({"retained_indices": list(chosen), "ranking": [{"idx": idx, "score": score} for idx, score in result],
                              "metrics": metrics([idx for idx, _ in result], question.gold)})
    judge_metrics = metrics([idx for idx, _ in filtered], question.gold)
    raw_metrics = metrics([idx for idx, _ in raw], question.gold)
    exact = {key: {"mean": statistics.mean(row["metrics"][key] for row in possibilities),
                   "judge_percentile_midrank": 100 * (sum(row["metrics"][key] < value - TOLERANCE for row in possibilities)
                       + 0.5 * sum(abs(row["metrics"][key] - value) <= TOLERANCE for row in possibilities)) / len(possibilities)}
             for key, value in judge_metrics.items()}
    return {"question_id": question.identifier, "raw_metrics": raw_metrics, "judge_metrics": judge_metrics,
            "retained_count": len(question.retained), "active_count": len(active),
            "judge_retained_indices": list(question.retained), "fallback": not question.retained,
            "exact_null": exact, "choices": possibilities}, reproduction


def summarize(rows, comparison, seeds, seed_start):
    keys = list(rows[0]["judge_metrics"])
    draws = []
    for seed in range(seed_start, seed_start + seeds):
        generator = random.Random(seed)
        choices = [generator.randrange(len(row["choices"])) for row in rows]
        draw = {key: statistics.mean(row["choices"][choice]["metrics"][key] for row, choice in zip(rows, choices)) for key in keys}
        draws.append({"seed": seed, "metrics": draw})
    summary = {}
    for key in keys:
        raw = statistics.mean(row["raw_metrics"][key] for row in rows)
        judge = statistics.mean(row["judge_metrics"][key] for row in rows)
        for label, actual in (("raw", raw), ("filtered", judge)):
            if not math.isclose(actual, comparison["metrics"][key][label], rel_tol=0, abs_tol=TOLERANCE):
                raise ValueError(f"{label} aggregate does not reproduce comparison {key}")
        values = np.asarray([draw["metrics"][key] for draw in draws])
        expected = statistics.mean(row["exact_null"][key]["mean"] for row in rows)
        less = int(np.sum(values < judge - TOLERANCE))
        equal = int(np.sum(np.abs(values - judge) <= TOLERANCE))
        greater = seeds - less - equal
        summary[key] = {"raw": raw, "judge": judge, "judge_delta_from_raw": judge - raw,
                        "exact_random_mean": expected, "exact_random_delta_from_raw": expected - raw,
                        "judge_minus_exact_random": judge - expected, "seeded_random_mean": float(values.mean()),
                        "seeded_random_sd": float(values.std(ddof=1)) if seeds > 1 else 0.0,
                        "seeded_random_quantiles": dict(zip(("p2.5", "p50", "p97.5"), map(float, np.quantile(values, [.025, .5, .975])))),
                        "judge_percentile_midrank": 100 * (less + .5 * equal) / seeds,
                        "random_less_than_judge": less, "random_equal_judge": equal, "random_greater_than_judge": greater,
                        "one_sided_randomization_p_ge_judge": (greater + equal + 1) / (seeds + 1)}
    return summary, draws


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pointer", type=Path, default=Path("runs/full-musique-judge-source.txt"))
    parser.add_argument("--judgments", type=Path, default=Path("runs/full-musique-openai"))
    parser.add_argument("--comparison", type=Path, default=Path("runs/full-musique-comparison.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--embedding-cache", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--seed-start", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.threads, args.batch_size, args.seeds) < 1:
        parser.error("threads, batch size, and seeds must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    from hyde_align import dense
    from hyde_align.dense import DenseRetriever, SentenceTransformerEncoder, MODEL_ID, MODEL_REVISION
    installed_source = Path(dense.__file__).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(installed_source).hexdigest() != PINNED_DENSE_SHA256:
        raise ValueError("installed dense.py differs from origin/milestone-pipeline pinned implementation")
    import torch
    torch.set_num_threads(args.threads)
    source = Path(args.source_pointer.read_text(encoding="utf-8-sig").strip())
    if source.name == "hyde.jsonl":
        source = source.parent
    comparison = read_json(args.comparison)
    questions = load_questions(source, args.judgments, comparison)
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformerEncoder(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                                         model_path=args.model_path, model_cache=args.model_cache,
                                         device="cpu", batch_size=args.batch_size)
    retriever = DenseRetriever(encoder, embedding_cache=args.embedding_cache)
    rows, reproduction = [], []
    for number, question in enumerate(questions, 1):
        row, check = evaluate_question(question, retriever)
        rows.append(row)
        reproduction.append(check)
        write_json(args.output / "reproduction.json", reproduction)
        if any(not check[variant][field] for variant in ("raw", "filtered") for field in ("ranking_match", "metrics_match")):
            raise ValueError(f"reference reproduction failed for {question.identifier}; see reproduction.json")
        retriever.windows.clear()
        print(f"Verified {number}/{len(questions)} questions", flush=True)
    summary, draws = summarize(rows, comparison, args.seeds, args.seed_start)
    write_json(args.output / "per_question.json", rows)
    write_json(args.output / "seeded_distribution.json", draws)
    inputs = [args.source_pointer, source / "hyde.jsonl", args.judgments / "hyde.jsonl",
              args.judgments / "decisions.jsonl", args.comparison]
    for variant in ("raw_run", "filtered_run"):
        inputs.extend(Path(comparison[variant]) / name for name in ("rankings.jsonl", "per_question.jsonl", "manifest.json", "summary.json"))
    inputs.append(Path(comparison["raw_run"]) / "candidates.jsonl")
    report = {"status": "complete", "questions": len(rows), "seeds": args.seeds, "seed_start": args.seed_start,
              "null": "Independently choose a uniform subset of active original passages per question, retaining the judge count. Zero retained uses the original question.",
              "aggregation": "Original normalize(mean(unit passage vectors)); score descending then numeric candidate idx ascending; question macro-average.",
              "exact_per_question_enumeration": True, "metrics": summary,
              "interpretation": "Conditional deletion control on these frozen questions and saved generations. No regenerated passages. Percentile uses half weight for ties; p-value uses greater-or-equal and a plus-one correction. Metrics are multiple correlated comparisons.",
              "configuration": {"dense_source_sha256": PINNED_DENSE_SHA256, "model_id": MODEL_ID,
                                "model_revision": MODEL_REVISION, "retriever": retriever.metadata,
                                "argv": sys.argv, "threads": args.threads},
              "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}}
    write_json(args.output / "summary.json", report)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
