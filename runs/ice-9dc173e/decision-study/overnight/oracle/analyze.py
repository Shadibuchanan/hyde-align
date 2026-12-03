"""Minimum-edit annotation-assisted intervention and selection/reader error counts."""
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
COHORTS = {
    "dev": ("validation", "jev/heldout", "three-way/7436622", "jev"),
    "confirmation": ("confirmation-inputs", "confirmation/results", "confirmation/results/reader", "selected_five"),
}


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def gold_repair(row, selected):
    rank = {p["idx"]: i for i, p in enumerate(row["context"])}
    assert len(rank) == 10 and len(selected) == 5 and len(set(selected)) == 5
    assert row["gold_sets"] and all(row["gold_sets"])
    available = [frozenset(rank[i] for i in support) for support in row["gold_sets"] if set(support) <= rank.keys()]
    feasible = [support for support in available if len(support) <= 5]
    if not available:
        return selected, "missing_from_ten"
    if not feasible:
        return selected, "requires_more_than_five"
    if any(support <= set(selected) for support in feasible):
        return selected, "complete"
    choices = (combo for combo in combinations(range(10), 5) if any(support <= set(combo) for support in feasible))
    repaired = min(choices, key=lambda combo: (len(set(selected) - set(combo)), sum(combo), combo))
    return repaired, "repairable"


def index(path):
    rows = records(path)
    result = {(r["dataset"], r["question_id"]): r for r in rows}
    assert len(result) == len(rows) == 120
    return result


def main():
    selections = []
    cohorts = {}
    for cohort, (input_dir, decision_dir, answer_dir, arm) in COHORTS.items():
        decisions = index(STUDY / decision_dir / "decisions.jsonl")
        answers = index(STUDY / answer_dir / "per_question.jsonl")
        assert decisions.keys() == answers.keys()
        cohorts[cohort] = {}
        for dataset in ("musique", "qasper"):
            tally = Counter()
            for row in records(STUDY / input_dir / (dataset + ".jsonl")):
                key = dataset, row["question_id"]
                answer = answers[key][arm]
                sources = [p["paragraph_id"] for p in row["context"]]
                chosen = set(decisions[key]["selected_ids"])
                assert chosen == set(answer["paragraph_ids"]) and len(sources) == len(set(sources)) == 10
                selected = tuple(i for i, source in enumerate(sources) if source in chosen)
                repaired, state = gold_repair(row, selected)
                assert bool(answer.get("complete_evidence", answer.get("complete"))) == (state == "complete")
                exact = bool(answer["exact_match"])
                tally[state] += 1
                tally[state + "_em"] += int(exact)
                tally[state + "_swaps"] += len(set(selected) - set(repaired))
                selections.append(dict(cohort=cohort, dataset=dataset, qid=key[1], indices=list(repaired),
                                       original_indices=list(selected), stage=state, original_exact=exact))
            assert sum(tally[s] for s in ("missing_from_ten","requires_more_than_five","complete","repairable")) == 60
            cohorts[cohort][dataset] = dict(sorted(tally.items()))
    assert len({(s["dataset"],s["qid"]) for s in selections}) == len(selections) == 240
    payload = "".join(json.dumps(s, sort_keys=True) + "\n" for s in selections).encode()
    (HERE / "selections.jsonl").write_bytes(payload)
    summary = {"sha256": hashlib.sha256(payload).hexdigest(), "by_cohort": cohorts}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
