"""Evaluate fixed reciprocal-rank fusion on the two frozen training cohorts."""
import csv
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from math import isclose, isfinite, log2
from pathlib import Path
from statistics import mean

import numpy as np


OUT = Path(__file__).resolve().parent
RUN = OUT.parents[1]
INPUT = RUN / "followups" / "ice-inputs" / "runs"
METHODS = ("bm25", "dense", "hyde")
METRICS = ("recall@10", "complete_support@10", "ndcg@10")
BOOTSTRAPS = 20_000
SEED = 7417094


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def by_method(path, ids):
    rows = read_lines(path)
    indexed = {(row["question_id"], row["method"]): row for row in rows}
    assert len(rows) == len(indexed) and set(indexed) == {(q, m) for q in ids for m in METHODS}
    return indexed


def fuse(orders):
    scores = defaultdict(Fraction)
    for order in orders:
        for rank, idx in enumerate(order, start=1):
            scores[idx] += Fraction(1, 60 + rank)
    return sorted(scores, key=lambda idx: (-scores[idx], idx))


def evaluate(order, gold_sets, k):
    top = order[:k]
    recalls = [len(g.intersection(top)) / len(g) for g in gold_sets]
    discounts = [1 / log2(rank + 2) for rank in range(k)]
    ndcg = max(
        sum(w for w, idx in zip(discounts, top) if idx in g) / sum(discounts[:len(g)])
        for g in gold_sets
    )
    return {f"recall@{k}": max(recalls), f"complete_support@{k}": float(max(recalls) == 1),
            f"ndcg@{k}": ndcg}


def bootstrap_weights(dataset, groups):
    rng = np.random.default_rng(SEED)
    weights = np.zeros((BOOTSTRAPS, len(groups)), dtype=int)
    labels = sorted(set(groups))
    indices = [np.flatnonzero(np.asarray(groups) == label) for label in labels]
    if dataset == "qasper":
        draws = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), BOOTSTRAPS)
        for column, group in enumerate(indices):
            weights[:, group] = draws[:, column, None]
    else:
        for group in indices:
            weights[:, group] = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), BOOTSTRAPS)
    return weights / weights.sum(axis=1, keepdims=True)


def cohort(dataset):
    folder = INPUT / f"{dataset}-comparison-7417094"
    ids = sorted(q["question_id"] for q in read_lines(folder / "questions.jsonl"))
    manifest_path = RUN / "baselines" / f"{dataset}-bm25" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert len(ids) == len(set(ids)) == 100 and ids == sorted(manifest["selected_ids"])
    assert "train" in manifest["source"]["filename"]
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    rankings = by_method(folder / "rankings.jsonl", ids)
    records = by_method(folder / "per_question.jsonl", ids)
    candidates = defaultdict(dict)
    for row in read_lines(folder / "candidates.jsonl"):
        pool = candidates[row["question_id"]]
        assert row["idx"] not in pool
        pool[row["idx"]] = row["paragraph_id"]
    assert set(candidates) == set(ids)

    rows, groups, saved_rankings = [], [], []
    for q in ids:
        pool = candidates[q]
        assert len(pool) == len(set(pool.values()))
        orders = {}
        for method in METHODS:
            rank, record = rankings[q, method], records[q, method]
            assert rank["manifest_sha256"] == record["manifest_sha256"] == manifest_hash
            assert rank["config_sha256"] == record["config_sha256"]
            assert rank["input_sha256"] == rankings[q, "bm25"]["input_sha256"]
            assert record["status"] == "complete" and record["candidate_count"] == len(pool)
            items = rank["ranking"]
            assert all(isfinite(i["score"]) and i["paragraph_id"] == pool[i["idx"]] for i in items)
            assert items == sorted(items, key=lambda i: (-i["score"], i["idx"]))
            order = [i["idx"] for i in items]
            assert len(order) == len(pool) and set(order) == set(pool)
            orders[method] = order
        variants = {"fusion": METHODS, "two_way": ("bm25", "dense")}
        for name, methods in variants.items():
            orders[name] = fuse(orders[m] for m in methods)
            if dataset == "qasper":
                saved_rankings.append(dict(question_id=q, method=name, ranking=[
                    dict(idx=i, paragraph_id=pool[i]) for i in orders[name][:10]
                ]))
        saved = records[q, "bm25"]
        gold = saved.get("gold_sets", [saved["gold_support_idxs"]])
        gold_sets = [set(g) for g in gold]
        assert all(g and g <= pool.keys() for g in gold_sets)
        assert set.union(*gold_sets) == set(saved["gold_support_idxs"])
        if dataset == "qasper":
            papers = {paragraph.rsplit(":", 1)[0] for paragraph in pool.values()}
            assert len(papers) == 1
            group = papers.pop()
        else:
            group = saved["hop"]
        groups.append(group)
        output = dict(dataset=dataset, question_id=q, bootstrap_group=group, candidates=len(pool))
        for method, order in orders.items():
            measured = {**evaluate(order, gold_sets, 5), **evaluate(order, gold_sets, 10)}
            if method in METHODS:
                record = records[q, method]
                assert record.get("gold_sets", [record["gold_support_idxs"]]) == gold
                assert all(isclose(v, record["metrics"][k], rel_tol=0, abs_tol=1e-12)
                           for k, v in measured.items())
            output.update({f"{method}_{k}": measured[k] for k in METRICS})
        for name in variants:
            output[f"{name}_top10_idxs"] = " ".join(map(str, orders[name][:10]))
        rows.append(output)

    averages = {m: {k: mean(r[f"{m}_{k}"] for r in rows) for k in METRICS} for m in orders}
    full = json.loads((INPUT / f"full-{dataset}-comparison.json").read_text())
    for method in METHODS:
        if method == "hyde":
            previous = {k: full["metrics"][k]["raw"] for k in METRICS}
        else:
            summary = RUN / "baselines" / f"{dataset}-{method}" / "summary.json"
            previous = json.loads(summary.read_text())["methods"][method]
        for k in METRICS:
            assert isclose(averages[method][k], previous[k], rel_tol=0, abs_tol=1e-12)
    weights = bootstrap_weights(dataset, groups)
    paired = {}
    comparisons = [("fusion", m) for m in (*METHODS, "two_way")] + [("two_way", m) for m in METHODS]
    for variant, method in comparisons:
        contrasts = paired.setdefault(variant, {})
        contrasts[method] = {}
        for k in METRICS:
            differences = np.array([r[f"{variant}_{k}"] - r[f"{method}_{k}"] for r in rows])
            intervals = np.quantile(weights @ differences, [0.025, 0.975])
            wins = int(np.count_nonzero(differences > 1e-12))
            losses = int(np.count_nonzero(differences < -1e-12))
            contrasts[method][k] = dict(delta=float(differences.mean()), ci95=intervals.tolist(),
                                        won=wins, lost=losses, tied=len(ids)-wins-losses)
    return rows, saved_rankings, dict(questions=len(ids), complete_lists=len(rankings), unique_groups=len(set(groups)),
                      candidate_range=[min(map(len, candidates.values())), max(map(len, candidates.values()))],
                      means=averages, fusion_minus_constituent=paired["fusion"],
                      two_way_minus_constituent=paired["two_way"])


if __name__ == "__main__":
    results, all_rows = {}, []
    for dataset in ("musique", "qasper"):
        rows, saved_rankings, results[dataset] = cohort(dataset)
        all_rows.extend(rows)
        if saved_rankings:
            with (OUT / "qasper_top10.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for row in saved_rankings:
                    stream.write(json.dumps(row) + "\n")
    with (OUT / "per_question.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
