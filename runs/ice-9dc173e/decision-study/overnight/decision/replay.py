"""Freeze or apply Jev decisions using local archives only."""
import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
from math import fsum, log
from pathlib import Path
import sqlite3
from statistics import median


OUT = Path(__file__).resolve().parent
STUDY = OUT.parents[1]
COHORTS = {
    "dev": (STUDY / "validation", STUDY / "jev/heldout"),
    "confirmation": (STUDY / "confirmation-inputs", STUDY / "confirmation/results"),
}
OPTIONS = {" ".join(map(str, labels)): labels for labels in combinations(range(1, 11), 5)}


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    if path.suffix == ".jsonl":
        data = "".join(json.dumps(item, sort_keys=True) + "\n" for item in value)
    else:
        data = json.dumps(value, sort_keys=True, indent=2) + "\n"
    path.write_bytes(data.encode())


def decisions(cohort):
    source, saved = COHORTS[cohort]
    inputs = {(ds, row["question_id"]): [p["paragraph_id"] for p in row["context"]]
              for ds in ("musique", "qasper") for row in rows(source / (ds + ".jsonl"))}
    choices = {(r["dataset"], r["question_id"]): r for r in rows(saved / "decisions.jsonl")}
    with closing(sqlite3.connect((saved / "receipts.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        receipts = {(ds, q): (h, raw) for ds, q, h, raw in db.execute("select * from receipts")}
    assert len(inputs) == len(choices) == len(receipts) == 120 and inputs.keys() == choices.keys() == receipts.keys()
    for (ds, q), ranked in sorted(inputs.items()):
        receipt_hash, raw = receipts[ds, q]
        response = json.loads(raw, parse_float=Decimal)["response"]
        record = choices[ds, q]
        order = record["display_order"]
        assert set(ranked) == set(order) and len(set(ranked)) == len(ranked) == len(order) == 10
        assert receipt_hash == record["prompt_hash"] and response["model"] == record["model"] == "jev-1.14.0"
        assert not record["used_bypass"]
        decision = response["answers"]["evidence_set"]
        masses = decision["probabilities"]
        assert decision["type"] == "choice" and masses.keys() == OPTIONS.keys()
        assert all(0 <= p <= 1 and p * 100 == int(p * 100) for p in masses.values())
        counts = {name: int(p * 100) for name, p in masses.items()}
        total = sum(counts.values())
        choice = decision["choice"]
        assert total == 100 and counts[choice] == max(counts.values())
        assert list(OPTIONS[choice]) == record["returned_labels"]
        assert [order[i - 1] for i in OPTIONS[choice]] == record["selected_ids"]
        positions = [ranked.index(pid) for pid in order]
        marginal = [0] * 10
        for name, count in counts.items():
            for label in OPTIONS[name]:
                marginal[positions[label - 1]] += count
        assert sum(marginal) == 500
        by_marginal = sorted(range(10), key=lambda i: (-marginal[i], i))
        entropy = -fsum((c / total) * log(c / total) for c in counts.values() if c)
        yield dict(cohort=cohort, dataset=ds, qid=q, entropy=entropy,
                   counts_by_rank=marginal, confidence=float(decision["confidence"]),
                   max_count=counts[choice], support=sum(c > 0 for c in counts.values()),
                   max_ties=sum(c == counts[choice] for c in counts.values()),
                   marginal_boundary_tie=marginal[by_marginal[4]] == marginal[by_marginal[5]],
                   map=sorted(positions[i - 1] for i in OPTIONS[choice]), marginal=sorted(by_marginal[:5]))


def frozen_gate():
    dev = list(decisions("dev"))
    return dict(entropy_cutoff_nats=median(d["entropy"] for d in dev), fit_questions=len(dev),
                fit_dataset_counts=dict(Counter(d["dataset"] for d in dev)),
                protocol_sha256=digest(OUT / "protocol.md"), source_receipts_sha256=digest(COHORTS["dev"][1] / "receipts.sqlite3"),
                rule="all ten iff entropy > cutoff; otherwise archived MAP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "select"])
    args = parser.parse_args()
    gate_path = OUT / "gate.json"
    gate = frozen_gate()
    if args.action == "freeze":
        if gate_path.exists():
            assert json.loads(gate_path.read_bytes()) == gate
        else:
            save(gate_path, gate)
        print(gate)
        return
    assert json.loads(gate_path.read_bytes()) == gate
    diagnostics, selections, inputs = [], [], {}
    for cohort, (source, saved) in COHORTS.items():
        files = [source / (ds + ".jsonl") for ds in ("musique", "qasper")]
        files.extend([saved / "decisions.jsonl", saved / "receipts.sqlite3"])
        inputs[cohort] = {str(p.relative_to(STUDY).as_posix()): digest(p) for p in files}
        for d in decisions(cohort):
            wide = d["entropy"] > gate["entropy_cutoff_nats"]
            arms = {"jev_map": d["map"], "jev_marginal": d["marginal"], "jev_entropy": list(range(10)) if wide else d["map"]}
            key = {k: d[k] for k in ("cohort", "dataset", "qid")}
            selections.extend(dict(**key, arm=arm, indices=indices) for arm, indices in arms.items())
            diagnostics.append(dict(**d, widened=wide))
    assert len(selections) == 720
    save(OUT / "selections.jsonl", selections)
    save(OUT / "diagnostics.jsonl", diagnostics)
    save(OUT / "manifest.json", dict(inputs=inputs, outputs={name: digest(OUT / name) for name in
         ("gate.json", "selections.jsonl", "diagnostics.jsonl", "protocol.md", "replay.py")}))
    print(len(selections), "selections", digest(OUT / "selections.jsonl"))


if __name__ == "__main__":
    main()
