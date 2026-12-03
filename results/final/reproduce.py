"""Replay the final evidence and reader measurements from frozen observations."""
import argparse
import csv
import hashlib
import json
import re
import string
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
METHODS = {"first5": "First five", "minilm": "MiniLM", "bge": "BGE", "jev": "Jev"}
DATASETS = {"musique": "MuSiQue", "qasper": "QASPER"}
SIZES = ("1.5B", "3B")


def tokens(text):
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", cleaned).split()


def answer_scores(prediction, references):
    predicted = tokens(prediction)
    best_f1 = 0.0
    exact = False
    for reference in references:
        gold = tokens(reference)
        exact |= predicted == gold
        common = sum((Counter(predicted) & Counter(gold)).values())
        if common:
            precision, recall = common / len(predicted), common / len(gold)
            best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return int(exact), best_f1


def score_question(question):
    row = {key: question[key] for key in ("dataset", "question_id", "bootstrap_group")}
    candidates = question["candidate_ids"]
    if len(set(candidates)) != 10 or len(candidates) != 10 or not question["references"]:
        raise ValueError(f"Invalid candidate pool or references for {row['question_id']}")
    for method in METHODS:
        selected = set(question["selected_ids"][method])
        if len(selected) != 5 or not selected.issubset(candidates):
            raise ValueError(f"Invalid {method} selection for {row['question_id']}")
        row[f"{method}_complete"] = int(any(
            support and selected.issuperset(support) for support in question["gold_sets"]
        ))
    for size in SIZES:
        for method in ("bge", "jev"):
            prediction = question["predictions"][f"{size}/{method}"]
            exact, f1 = answer_scores(prediction, question["references"])
            row[f"{size}_{method}_exact_match"] = exact
            row[f"{size}_{method}_f1"] = f1
    return row


def summarize(rows, manifest):
    summary = {}
    for dataset in DATASETS:
        sample = [row for row in rows if row["dataset"] == dataset]
        if len(sample) != manifest["questions"][dataset]:
            raise ValueError(f"Unexpected number of questions for {dataset}")
        groups, index = np.unique([row["bootstrap_group"] for row in sample], return_inverse=True)
        draws = np.random.default_rng(manifest["bootstrap_seed"]).integers(
            len(groups), size=(manifest["bootstrap_draws"], len(groups))
        )
        sizes = np.bincount(index)[draws].sum(axis=1)
        readers = {}
        for size in SIZES:
            delta = np.array([row[f"{size}_jev_f1"] - row[f"{size}_bge_f1"] for row in sample])
            resampled = np.bincount(index, weights=delta)[draws].sum(axis=1) / sizes
            readers[size] = {
                "exact_matches": {m: sum(r[f"{size}_{m}_exact_match"] for r in sample) for m in ("bge", "jev")},
                "mean_f1": {m: mean(r[f"{size}_{m}_f1"] for r in sample) for m in ("bge", "jev")},
                "delta_f1_points": round(float(delta.mean()) * 100, 6),
                "ci95_points": np.round(np.quantile(resampled, [0.025, 0.975]) * 100, 6).tolist(),
            }
        summary[dataset] = {
            "questions": len(sample),
            "groups": len(groups),
            "complete": {m: sum(r[f"{m}_complete"] for r in sample) for m in METHODS},
            "jev_only_vs_bge": sum(r["jev_complete"] > r["bge_complete"] for r in sample),
            "bge_only_vs_jev": sum(r["bge_complete"] > r["jev_complete"] for r in sample),
            "readers": readers,
        }
    return summary


def draw_charts(summary, output):
    fig, ax = plt.subplots(figsize=(7.6, 3.5), layout="constrained")
    colors = ("#aab7c4", "#728a9e", "#37566e", "#007b70")
    for i, (method, label) in enumerate(METHODS.items()):
        positions = np.arange(2) + (i - 1.5) * 0.19
        counts = [summary[d]["complete"][method] for d in DATASETS]
        bars = ax.bar(positions, counts, width=0.17, label=label, color=colors[i])
        ax.bar_label(bars, padding=2)
    ax.set(xticks=[0, 1], xticklabels=list(DATASETS.values()), ylim=(0, 60),
           ylabel="Questions with complete evidence (of 60)", title="Evidence retained in five passages")
    ax.legend(ncols=4, frameon=False, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "evidence.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.2), layout="constrained")
    labels = []
    ax.axvline(0, color="#7c8387", linestyle="--", linewidth=1)
    for dataset in DATASETS:
        for size in SIZES:
            result = summary[dataset]["readers"][size]
            value = result["delta_f1_points"]
            low, high = result["ci95_points"]
            ax.errorbar(value, len(labels), xerr=[[value-low], [high-value]],
                        fmt="o", capsize=4, color="#007b70")
            labels.append(f"{DATASETS[dataset]}   {size}")
    ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels)-0.5, -0.5),
           xlabel="Jev minus BGE (answer F1 points, 95% paired interval)",
           title="Reader response to Jev’s passage selection")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output / "answer-f1.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    output = parser.parse_args().output
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    data = (HERE / "observations.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["observations_sha256"]:
        raise ValueError("Frozen observations differ from the manifest")
    rows = [score_question(json.loads(line)) for line in data.splitlines()]
    ids = {(r["dataset"], r["question_id"]) for r in rows}
    if len(ids) != len(rows) or {r["dataset"] for r in rows} != DATASETS.keys():
        raise ValueError("Unexpected dataset or duplicate question")
    summary = summarize(rows, manifest)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "confirmation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    draw_charts(summary, output)


if __name__ == "__main__":
    main()
