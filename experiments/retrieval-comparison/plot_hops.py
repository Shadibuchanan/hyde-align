"""Plot MuSiQue complete evidence at five by the question's annotated hop count."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    here = Path(__file__).resolve().parent
    with (here.parents[1] / "results/final/confirmation.csv").open(encoding="utf-8") as stream:
        readers = {row["question_id"]: row for row in csv.DictReader(stream) if row["dataset"] == "musique"}
    counts = {hop: [0, 0, 0, 0] for hop in (2, 3, 4)}
    sizes = dict.fromkeys(counts, 0)
    for line in (here / "per_question.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["dataset"] != "musique":
            continue
        qid = row["question_id"]
        hop = int(qid.split("hop", 1)[0])
        sizes[hop] += 1
        values = (row["bm25"]["complete"], row["dense"]["complete"],
                  int(readers[qid]["bge_complete"]), row["jev"]["complete"])
        for i, value in enumerate(values):
            counts[hop][i] += value
    if list(sizes.values()) != [20, 20, 20]:
        raise ValueError(f"Unexpected MuSiQue stratum sizes: {sizes}")
    fig, ax = plt.subplots(figsize=(5, 2.45), layout="constrained")
    methods = ["BM25", "Dense", "BGE", "Jev"]
    colors = ["#bac4cd", "#8195a6", "#405d75", "#087b70"]
    for i, (method, color) in enumerate(zip(methods, colors)):
        x = [hop + (i - 1.5) * 0.20 for hop in counts]
        bars = ax.bar(x, [v[i] for v in counts.values()], width=0.18, label=method, color=color)
        ax.bar_label(bars, fontsize=8, padding=1)
    ax.set(xticks=list(counts), xticklabels=["2-hop", "3-hop", "4-hop"],
           ylabel="Complete evidence (of 20)", ylim=(0, 21), yticks=[0, 5, 10, 15, 20])
    ax.legend(frameon=False, ncols=4, fontsize=8, loc="upper right", columnspacing=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(here / "hop-coverage.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
