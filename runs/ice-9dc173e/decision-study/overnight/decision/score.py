"""Score the frozen selections on the annotated ten-paragraph pools."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from statistics import mean

import numpy as np

from replay import COHORTS, OUT, STUDY, digest, rows, save
import json


METRICS = ("complete", "recall")


def evidence(selected, gold):
    recall = max(len(selected & g) / len(g) for g in gold)
    return dict(complete=int(recall == 1), recall=recall)


def summarize(local):
    n = len(local)
    group_idx = np.unique([r["group"] for r in local], return_inverse=True)[1]
    n_groups = max(group_idx) + 1
    rng = np.random.default_rng(9137)
    draws = rng.integers(n_groups, size=(20000, n_groups))
    sizes = np.bincount(group_idx)[draws].sum(axis=1)

    def sampled_means(values):
        return np.bincount(group_idx, weights=values)[draws].sum(axis=1) / sizes

    def ci(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    wide = np.array([int(r["widened"]) for r in local])
    k = int(wide.sum())
    arms = {a: {m: mean(r["arms"][a][m] for r in local) for m in METRICS} for a in local[0]["arms"]}
    pairs = {}
    for m in METRICS:
        base, marginal, ten = (np.array([r["arms"][a][m] for r in local]) for a in ("jev_map", "jev_marginal", "ten"))
        delta = marginal - base
        pairs["marginal_minus_map_" + m] = dict(delta=delta.mean(), ci95=ci(sampled_means(delta)),
            gains=int((delta > 0).sum()), losses=int((delta < 0).sum()))
        rescue = ten - base
        assert min(rescue) >= 0
        random_score = base.mean() + wide.mean() * rescue.mean()
        arms.setdefault("matched_random_widening", {})[m] = random_score
        observed = (wide * rescue).mean() - wide.mean() * rescue.mean()
        boot = sampled_means(wide * rescue) - sampled_means(wide) * sampled_means(rescue)
        pairs["entropy_minus_matched_random_" + m] = dict(delta=observed, ci95=ci(boot))
        if m == "complete":
            possible, observed_rescues = int(rescue.sum()), int(wide @ rescue)
            favorable = sum(comb(possible, j) * comb(n - possible, k - j)
                            for j in range(observed_rescues, min(k, possible) + 1) if k - j <= n - possible)
            routing = dict(total_rescuable=possible, widened_rescued=observed_rescues,
                           random_expected_rescued=k * possible / n, random_upper_tail=favorable / comb(n, k))
    return dict(questions=n, groups=int(n_groups), wide_questions=k, mean_paragraphs=5 + k * 5 / n,
                marginal_changed_sets=sum(r["changed"] for r in local),
                marginal_boundary_ties=sum(r["marginal_boundary_tie"] for r in local),
                complete_routing=routing, arms=arms, paired=pairs)


def main():
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    for path, expected in manifest["outputs"].items():
        assert digest(OUT / path) == expected
    selected = defaultdict(dict)
    for r in rows(OUT / "selections.jsonl"):
        arms = selected[r["cohort"], r["dataset"], r["qid"]]
        assert r["arm"] not in arms
        arms[r["arm"]] = r["indices"]
    diag = {(r["cohort"], r["dataset"], r["qid"]): r for r in rows(OUT / "diagnostics.jsonl")}
    assert selected.keys() == diag.keys() and len(diag) == 240
    scored = []
    groups = defaultdict(list)
    for cohort, (source, saved) in COHORTS.items():
        for path, expected in manifest["inputs"][cohort].items():
            assert digest(STUDY / path) == expected
        archive_path = saved / ("per_question.jsonl" if cohort == "dev" else "reader/per_question.jsonl")
        archive = {(r["dataset"], r["question_id"]): r for r in rows(archive_path)}
        for ds in ("musique", "qasper"):
            for r in rows(source / (ds + ".jsonl")):
                q = r["question_id"]
                key = cohort, ds, q
                d = diag[key]
                ids = [p["idx"] for p in r["context"]]
                assert len(set(ids)) == len(ids) == 10
                gold = list(map(set, r["gold_sets"]))
                assert gold and all(gold)
                policies = dict(selected[key], first_five=list(range(5)), ten=list(range(10)))
                scores = {arm: evidence({ids[i] for i in pos}, gold) for arm, pos in policies.items()}
                random_scores = [evidence(set(subset), gold) for subset in combinations(ids, 5)]
                scores["random_five"] = {m: mean(s[m] for s in random_scores) for m in METRICS}
                archived = archive[ds, q]
                for label, ref in [("jev_map", "jev" if cohort == "dev" else "selected_five"),
                                   ("first_five", "first" if cohort == "dev" else "first_five")]:
                    assert all(scores[label][m] == archived[ref][m] for m in METRICS)
                if cohort == "dev":
                    assert scores["ten"] == archived["top_ten"]
                out = dict(cohort=cohort, dataset=ds, qid=q, group=r["group"], widened=d["widened"],
                    marginal_boundary_tie=d["marginal_boundary_tie"], changed=d["marginal"] != d["map"], arms=scores)
                scored.append(out)
                groups[cohort, ds].append(out)
    assert Counter((r["cohort"], r["dataset"]) for r in scored) == {key: 60 for key in groups} and len(groups) == 4
    summary = {cohort: {ds: summarize(groups[cohort, ds]) for ds in ("musique", "qasper")} for cohort in COHORTS}
    save(OUT / "evidence_per_question.jsonl", scored)
    save(OUT / "evidence_summary.json", summary)
    for cohort, datasets in summary.items():
        for ds, data in datasets.items():
            print(cohort, ds, json.dumps(data))


if __name__ == "__main__":
    main()
