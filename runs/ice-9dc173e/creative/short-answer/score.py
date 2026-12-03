"""Score the recorded 2x2 completions and verify prompts against the source archives."""
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

from reader import ADDITION, HASHES, pinned


def interval(values):
    rng = random.Random(121)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(4000))
    return [draws[99], draws[3899]]


def compare(left, right):
    assert set(left) == set(right)
    ids = sorted(left)
    em = [right[q]["exact_match"] - left[q]["exact_match"] for q in ids]
    f1 = [right[q]["f1"] - left[q]["f1"] for q in ids]
    wins, losses = em.count(1), em.count(-1)
    discordant = wins + losses
    return {
        "n": len(ids), "delta_em": mean(em), "delta_f1": mean(f1),
        "delta_em_bootstrap95": interval(em), "delta_f1_bootstrap95": interval(f1),
        "both_exact": sum(left[q]["exact_match"] and right[q]["exact_match"] for q in ids),
        "both_inexact": sum(not left[q]["exact_match"] and not right[q]["exact_match"] for q in ids),
        "em_gain_ids": [q for q, v in zip(ids, em) if v == 1], "em_loss_ids": [q for q, v in zip(ids, em) if v == -1],
        "mcnemar_exact_two_sided_p": min(1, 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses)+1)) / 2**discordant),
        "f1_win_tie_loss": [sum(x > 0 for x in f1), f1.count(0), sum(x < 0 for x in f1)],
        "changed_prediction": sum(left[q]["prediction"] != right[q]["prediction"] for q in ids),
        "abstention_gains": sum(not left[q]["insufficient"] and right[q]["insufficient"] for q in ids),
        "abstention_losses": sum(left[q]["insufficient"] and not right[q]["insufficient"] for q in ids),
    }


def main(output, archives):
    code, _ = pinned.canonical(Path("."))
    metadata = json.loads((output / "provenance.json").read_bytes())
    config = metadata["answer_config"]
    saved = {}
    for method, expected_hash in HASHES.items():
        path = archives / f"{method}.jsonl"
        assert pinned.sha(path.read_bytes()) == expected_hash == metadata["archives_sha256"][method]
        saved[method] = pinned.indexed(pinned.read(path))
    assert len(saved["hyde"]) == 100 and set(saved["hyde"]) == set(saved["dense"])
    groups = {(method, arm): {} for method in HASHES for arm in ("original", "short")}
    records = pinned.read(output / "responses.jsonl")
    assert len(records) == len({r["response"]["id"] for r in records}) == 400
    for record in records:
        qid, method, arm = (record[k] for k in ("question_id", "method", "arm"))
        old = saved[method][qid]
        assert old["references"] == saved["hyde"][qid]["references"] and old["question"] == saved["hyde"][qid]["question"]
        context = pinned.context_bytes(old["context"])
        assert pinned.sha(context) == record["context_sha256"]
        original = config["prompt"].format(context=context, question=old["question"])
        expected = original + ("\n\n" + ADDITION if arm == "short" else "")
        assert pinned.sha(original) == record["original_prompt_sha256"] and pinned.sha(expected) == record["prompt_sha256"]
        choice = record["response"]["choices"][0]
        parsed, invalid = pinned.parse_output(choice["message"]["content"])
        prediction = "" if parsed["insufficient"] else parsed["answer"]
        valid_labels = {p["label"] for p in old["context"]}
        labels = [str(label).strip().strip("[]").upper() for label in parsed["citations"]]
        assert qid not in groups[method, arm]
        groups[method, arm][qid] = {"prediction": prediction, **pinned.score(prediction, old["references"], code),
                                    "insufficient": parsed["insufficient"], "invalid_json": invalid,
                                    "invalid_citations": [label for label in labels if label not in valid_labels],
                                    "citations": labels, "finish_reason": choice["finish_reason"]}
    ids = sorted(saved["hyde"])
    assert all(set(rows) == set(ids) for rows in groups.values())
    summaries = {}
    for (method, arm), rows in groups.items():
        entries = list(rows.values())
        summaries[f"{method}_{arm}"] = {
            "n": len(entries), **{k: mean(r[k] for r in entries) for k in ("exact_match", "f1")},
            **{k: sum(r[k] for r in entries) for k in ("invalid_json", "insufficient")},
            "rows_with_invalid_citations": sum(bool(r["invalid_citations"]) for r in entries),
            "length_stops": sum(r["finish_reason"] == "length" for r in entries),
            "mean_words_when_answered": mean(len(r["prediction"].split()) for r in entries if not r["insufficient"]),
        }
    paired = {method + "_short_minus_original": compare(groups[method, "original"], groups[method, "short"]) for method in HASHES}
    paired.update({arm + "_hyde_minus_dense": compare(groups["dense", arm], groups["hyde", arm]) for arm in ("original", "short")})
    drift = {method: compare(saved[method], groups[method, "original"]) for method in HASHES}
    interaction = {}
    for metric in ("exact_match", "f1"):
        diffs = [(groups["hyde", "short"][q][metric] - groups["hyde", "original"][q][metric]) -
                 (groups["dense", "short"][q][metric] - groups["dense", "original"][q][metric]) for q in ids]
        interaction[metric] = {"delta": mean(diffs), "paired_bootstrap95": interval(diffs)}
    with (output / "per_question.jsonl").open("w", encoding="utf-8") as writer:
        for qid in ids:
            row = {"question_id": qid, "question": saved["hyde"][qid]["question"], "references": saved["hyde"][qid]["references"],
                   **{f"{method}_{arm}": g[qid] for (method, arm), g in groups.items()}}
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"dataset": metadata["dataset"], "scope": "Raw HyDE and dense, fresh original and short instructions",
               "verified_response_ids": len(records), "verified_prompt_hashes": len(records),
               "retrieval_contexts_byte_matched_across_arms_and_archive": 200, "arms": summaries,
               "paired": paired, "interaction_short_effect_hyde_minus_dense": interaction,
               "fresh_original_minus_archived": drift, "bootstrap": "4000 paired question resamples, seed 121; exploratory unadjusted intervals."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
