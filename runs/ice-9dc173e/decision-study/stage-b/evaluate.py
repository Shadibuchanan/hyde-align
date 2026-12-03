"""Score sealed predictions. References and support labels are read only here."""
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import string

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
INPUT = RUN / "followups" / "ice-inputs" / "runs"
STAGES = {"musique": "7418681", "qasper": "7419487"}
ARMS = ("bypass", "uniform", "independent", "joint", "foreign", "whole_pool")
METRICS = ("complete", "recall", "literal")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def normalized(text):
    words = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", words).split())


def measures(chosen, gold, mentions):
    selected = set(chosen)
    recall = max(len(selected & g) / len(g) for g in gold)
    return np.array([float(recall == 1), recall, float(bool(selected & mentions))])


def validate_decision(row):
    pool = row["pool"]
    assert len(set(pool)) == len(pool) == 10 and row["bypass"] == pool[:5]
    scores = {int(k): v for k, v in row["singleton_scores"].items()}
    order = sorted(pool, key=scores.get, reverse=True)
    assert row["independent"] == order[:5]
    for label in ("joint", "foreign"):
        picked = [order[0]]
        for logits in row[label + "_steps"]:
            remaining = [i for i in pool if i not in picked]
            assert set(remaining) == set(map(int, logits))
            picked.append(max(remaining, key=lambda i: logits[str(i)]))
        assert len(set(picked)) == 5 and picked == row[label]


def analyze(dataset):
    decision_path = HERE / f"{dataset}_decisions.jsonl"
    predictions = rows(decision_path)
    labels_path = INPUT / f"full-{dataset}-filtered-{STAGES[dataset]}" / "per_question.jsonl"
    labels = {r["question_id"]: r for r in rows(labels_path)}
    answer_path = RUN / "followups" / "answer-results" / dataset / "answers.jsonl"
    references = {}
    for r in rows(answer_path):
        key = r["question_id"]
        assert references.setdefault(key, r["references"]) == r["references"]
    candidates = defaultdict(dict)
    for r in rows(INPUT / f"{dataset}-comparison-7417094" / "candidates.jsonl"):
        candidates[r["question_id"]][r["idx"]] = normalized(r["text"])
    assert len(predictions) == 100 and set(labels) == set(references) == {r["question_id"] for r in predictions}
    records = []
    for r in predictions:
        validate_decision(r)
        q = r["question_id"]
        label = labels[q]
        gold = [set(s) for s in label.get("gold_sets", [label["gold_support_idxs"]])]
        assert gold and all(gold)
        refs = {normalized(x) for x in references[q]} - {""}
        mentions = {i for i in r["pool"] if any(f" {ref} " in f" {candidates[q][i]} " for ref in refs)}
        scores = {}
        for arm in ARMS:
            if arm == "uniform":
                values = np.mean([measures(ids, gold, mentions) for ids in combinations(r["pool"], 5)], axis=0)
            else:
                values = measures(r["pool"] if arm == "whole_pool" else r[arm], gold, mentions)
            scores[arm] = dict(zip(METRICS, values.tolist()))
        for cut, arm in [(5, "bypass"), (10, "whole_pool")]:
            assert np.isclose(scores[arm]["complete"], label["metrics"][f"complete_support@{cut}"])
            assert np.isclose(scores[arm]["recall"], label["metrics"][f"recall@{cut}"])
        records.append(dict(question_id=q, cluster=r["cluster"], scores=scores,
                            subgroup=label.get("hop", label.get("answer_type"))))
    groups = sorted({r["cluster"] for r in records})
    group_idx = np.array([groups.index(r["cluster"]) for r in records])
    rng = np.random.default_rng(42)
    counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)[:, group_idx]
    masses = counts.sum(axis=1)
    summary = {}
    differences = {}
    for metric in METRICS:
        vectors = {a: np.array([r["scores"][a][metric] for r in records]) for a in ARMS}
        summary[metric] = {a: v.mean() for a, v in vectors.items()}
        for left, right in [("joint", "independent"), ("independent", "bypass"), ("joint", "bypass"),
                            ("joint", "foreign"), ("independent", "uniform")]:
            delta = vectors[left] - vectors[right]
            ci = np.quantile((counts @ delta) / masses, [.025, .975]).tolist()
            differences.setdefault(left + "_minus_" + right, {})[metric] = {
                "delta": delta.mean(), "ci95": ci, "wins": int(sum(delta > 1e-12)),
                "losses": int(sum(delta < -1e-12))}
    return dict(questions=len(records), clusters=len(groups), mean=summary, paired=differences,
                changed_membership_joint_vs_independent=sum(set(r["joint"]) != set(r["independent"]) for r in predictions),
                input_sha256={f.name if f != answer_path else "archived_answers.jsonl": hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in [decision_path, labels_path, answer_path]}), records


if __name__ == "__main__":
    results = {}
    for ds in STAGES:
        results[ds], records = analyze(ds)
        with (HERE / f"{ds}_metrics.jsonl").open("w", encoding="utf8") as out:
            for record in records:
                out.write(json.dumps(record) + "\n")
    (HERE / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")
