"""Score three five-paragraph policies on identical annotated questions."""
import json
from statistics import mean

from selector import DATASETS, VALIDATION, read_jsonl
from evaluate import bootstrap, metrics


def costs(gpt, jev):
    prompt = sum(r["prompt_tokens"] for r in gpt)
    cached = sum(r["prompt_tokens_details"]["cached_tokens"] for r in gpt)
    completion = sum(r["completion_tokens"] for r in gpt)
    inputs = sum(r["input_tokens"] for r in jev)
    return {
        "first": {"selector_usd": 0},
        "gpt": {"input_tokens": prompt, "cached_input_tokens": cached, "output_tokens": completion,
                "selector_usd": ((prompt - cached) * .40 + cached * .10 + completion * 1.60) / 1e6},
        "jev": {"input_tokens": inputs, "output_tokens": sum(r["output_tokens"] for r in jev),
                "selector_usd": inputs * .042 / 1e6},
    }


def paired(rows, treatment, baseline):
    groups = [r["group"] for r in rows]
    out = {}
    for metric in ("complete", "recall"):
        deltas = [r[treatment][metric] - r[baseline][metric] for r in rows]
        out[metric] = {"delta": mean(deltas), "ci95": bootstrap(deltas, groups),
                       "gains": sum(x > 0 for x in deltas), "losses": sum(x < 0 for x in deltas)}
    return out


def score(cases, decisions, directory):
    by_key = {(r["dataset"], r["question_id"]): r for r in decisions}
    rows = []
    summary = {}
    for ds in DATASETS:
        source = {r["question_id"]: r for r in read_jsonl(VALIDATION / (ds + ".jsonl"))}
        subset = [c for c in cases if c.dataset == ds]
        local_rows, jev_usage = [], []
        for case in subset:
            record = source[case.question_id]
            jev = by_key[ds, case.question_id]
            ids = {p["paragraph_id"]: p["idx"] for p in record["context"]}
            gold = [set(g) for g in record["gold_sets"]]
            arms = {"first": case.first, "gpt": case.gpt["selected_ids"], "jev": jev["selected_ids"],
                    "top_ten": case.display_order}
            row = {"dataset": ds, "question_id": case.question_id, "group": record["group"]}
            for name, selected in arms.items():
                row[name] = metrics({ids[i] for i in selected}, gold)
            row["jev_fallback"] = jev["used_bypass"]
            row["gpt_fallback"] = case.gpt["used_bypass"]
            local_rows.append(row)
            jev_usage.append(jev["usage"])
        rows.extend(local_rows)
        summary[ds] = {
            "questions": len(local_rows), "groups": len({r["group"] for r in local_rows}),
            "arms": {name: {"complete_count": int(sum(r[name]["complete"] for r in local_rows)),
                            "complete": mean(r[name]["complete"] for r in local_rows),
                            "recall": mean(r[name]["recall"] for r in local_rows)}
                     for name in ("first", "gpt", "jev", "top_ten")},
            "fallbacks": {name: sum(r[name + "_fallback"] for r in local_rows) for name in ("gpt", "jev")},
            "paired": {f"{a}_minus_{b}": paired(local_rows, a, b) for a, b in (
                ("gpt", "first"), ("jev", "first"), ("jev", "gpt"))},
            "cost_from_saved_responses": costs([c.gpt["usage"] for c in subset], jev_usage),
        }
    for name, contents in (("decisions.jsonl", decisions), ("per_question.jsonl", rows)):
        (directory / name).write_text("".join(json.dumps(r) + "\n" for r in contents), encoding="utf-8")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
