"""Support coverage over original paragraph identities."""

import math


def validate_ranking(ranking, candidate_ids):
    if not ranking:
        raise ValueError("empty_ranking")
    ids = [idx for idx, score in ranking]
    if any(type(idx) is not int or idx not in candidate_ids for idx in ids):
        raise ValueError("unknown_ranked_idx")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate_ranked_idx")
    if any(not math.isfinite(score) for idx, score in ranking):
        raise ValueError("nonfinite_score")
    if set(ids) != candidate_ids:
        raise ValueError("incomplete_ranking")


def metrics(ranked_ids, gold):
    result = {}
    for cutoff in (5, 10):
        prefix = set(ranked_ids[:cutoff])
        result[f"recall@{cutoff}"] = len(prefix & gold) / len(gold)
        result[f"complete_support@{cutoff}"] = float(gold <= prefix)
        dcg = sum(1 / math.log2(rank + 2) for rank, idx in enumerate(ranked_ids[:cutoff]) if idx in gold)
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(gold), cutoff)))
        result[f"ndcg@{cutoff}"] = dcg / ideal
    return result


def aggregate(rows):
    return {"count": len(rows), **{
        key: sum(row["metrics"][key] for row in rows) / len(rows)
        for key in rows[0]["metrics"]
    }}
