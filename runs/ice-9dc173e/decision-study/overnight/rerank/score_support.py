"""Verify selection positions, reproduce saved control metrics, then compare complete support."""
from collections import Counter
import json
from statistics import mean
import sys

from rank import COHORTS, DATASETS, HERE, STUDY, digest, jsonl, write

sys.path.insert(0, str(STUDY / "panel"))
from evaluate import bootstrap, metrics


def compare(directory=HERE):
    decisions = jsonl(directory / "selections.jsonl")
    scores = jsonl(directory / "scores.jsonl")
    keys = [(r["cohort"], r["dataset"], r["qid"]) for r in decisions]
    assert len(keys) == len(set(keys)) == len(scores) == 240
    scores_by_key = {(r["cohort"], r["dataset"], r["qid"]): r for r in scores}
    assert set(keys) == scores_by_key.keys()
    provenance = json.loads((directory / "provenance.json").read_bytes())
    assert provenance["selection_sha256"] == digest(directory / "selections.jsonl")
    assert provenance["scores_sha256"] == digest(directory / "scores.jsonl")
    per_question, summary = [], {}
    for cohort, folder in COHORTS.items():
        dev = cohort == "dev"
        choice_path = STUDY / ("jev/heldout/decisions.jsonl" if dev else "confirmation/results/decisions.jsonl")
        metric_path = STUDY / ("jev/heldout/per_question.jsonl" if dev else "confirmation/results/reader/per_question.jsonl")
        archived = {(r["dataset"], r["question_id"]): r for r in jsonl(metric_path)}
        choices = {(r["dataset"], r["question_id"]): r for r in jsonl(choice_path)}
        for ds in DATASETS:
            source_path = STUDY / folder / (ds + ".jsonl")
            assert provenance["input_sha256"][f"{cohort}/{ds}"] == digest(source_path)
            source = {r["question_id"]: r for r in jsonl(source_path)}
            subset = [d for d in decisions if (d["cohort"], d["dataset"]) == (cohort, ds)]
            assert len(subset) == 60 and {d["qid"] for d in subset} == source.keys()
            rows = []
            for selected in subset:
                q = selected["qid"]
                detail = scores_by_key[cohort, ds, q]
                row = source[q]
                ctx = row["context"]
                names = [p["paragraph_id"] for p in ctx]
                indices = selected["indices"]
                assert indices == detail["indices"] == sorted(set(indices)) and len(indices) == 5
                assert sorted(indices) == sorted(sorted(range(10), key=lambda i: (-detail["logits"][i], i))[:5])
                assert names == detail["paragraph_ids"] and [names[i] for i in indices] == detail["selected_ids"]
                assert all(p["paragraph_id"].endswith(":p" + str(p["idx"])) for p in ctx)
                jev = choices[ds, q]
                assert jev["model"] == "jev-1.14.0" and set(jev["display_order"]) == set(names)
                jev_idx = sorted(names.index(pid) for pid in jev["selected_ids"])
                assert len(set(jev_idx)) == len(jev_idx) == 5
                gold = [set(g) for g in row["gold_sets"]]
                arm_positions = dict(first=range(5), jev=jev_idx, reranker=indices, pool=range(10))
                result = {arm: metrics({ctx[i]["idx"] for i in positions}, gold)
                          for arm, positions in arm_positions.items()}
                control = archived[ds, q]
                assert control["group"] == row["group"]
                for arm, saved in [("first", "first" if dev else "first_five"), ("jev", "jev" if dev else "selected_five")]:
                    assert all(control[saved][m] == result[arm][m] for m in ("complete", "recall"))
                overlap = len(set(indices) & set(jev_idx))
                truncated = [i for i in range(10) if detail["input_tokens"][i] > detail["tokens_used"][i]]
                rows.append(dict(cohort=cohort, dataset=ds, qid=q, group=row["group"], **result,
                                 jev_positions=jev_idx, reranker_positions=indices, overlap=overlap,
                                 truncated_positions=truncated, max_pair_tokens=max(detail["input_tokens"]),
                                 truncated_tokens=sum(detail["input_tokens"]) - sum(detail["tokens_used"])))
            groups = [r["group"] for r in rows]
            paired = {}
            for left, right in [("jev", "reranker"), ("reranker", "first")]:
                delta = {m: [r[left][m] - r[right][m] for r in rows] for m in ("complete", "recall")}
                paired[left + "_minus_" + right] = {
                    **{m: dict(delta=mean(v), ci95=bootstrap(v, groups)) for m, v in delta.items()},
                    "left_only_complete": sum(v > 0 for v in delta["complete"]),
                    "right_only_complete": sum(v < 0 for v in delta["complete"]),
                    "both_complete": sum(bool(r[left]["complete"] and r[right]["complete"]) for r in rows),
                    "neither_complete": sum(not (r[left]["complete"] or r[right]["complete"]) for r in rows)}
            summary[f"{cohort}/{ds}"] = dict(
                questions=len(rows), clusters=len(set(groups)),
                arms={arm: dict(complete_count=int(sum(r[arm]["complete"] for r in rows)),
                                mean_recall=mean(r[arm]["recall"] for r in rows)) for arm in arm_positions},
                paired=paired, selection_overlap=dict(sorted(Counter(r["overlap"] for r in rows).items())),
                truncation=dict(pairs=sum(len(r["truncated_positions"]) for r in rows), total_pairs=10 * len(rows),
                                questions=sum(bool(r["truncated_positions"]) for r in rows),
                                tokens_dropped=sum(r["truncated_tokens"] for r in rows),
                                max_pair_tokens=max(r["max_pair_tokens"] for r in rows)))
            per_question.extend(rows)
    write(directory / "per_question.jsonl", "".join(json.dumps(r) + "\n" for r in per_question))
    write(directory / "summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
