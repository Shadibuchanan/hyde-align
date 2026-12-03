"""Cross-fit a signed F1-gain model on frozen dense-first decisions."""
import hashlib
import json
import math
import re
import runpy
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
RUN = OUT.parents[1]
BASE = runpy.run_path(str(RUN / "followups/answer_control.py"))
SCORER, SCORER_HASH = BASE["canonical"](RUN)
FEATURES = ("abstention", "invalid_json", "length_limit", "log_question_words",
            "log_prediction_words", "yes_no_question", "valid_citations",
            "best_question_coverage", "cited_prediction_coverage")
STOP = set("a an and are as at be by do does for from in is it of on or the to was were what which who with".split())
YES_NO = set("am are can could did do does had has have is may should was were will would".split())
RIDGE = 20.0
N_FOLDS = 5
SEED = 20261130


def stable(value):
    return hashlib.sha256(value.encode()).hexdigest()


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def coverage(need, evidence):
    return len(need.intersection(evidence)) / len(need) if need else 0.0


def features(question, prediction, insufficient, raw_output, finish_reason, context, citations):
    """The signature lists every input the policy can use before buying a retry."""
    try:
        json.loads(raw_output)
        malformed = False
    except json.JSONDecodeError:
        malformed = True
    q_words = words(question)
    p_words = words(re.sub(r"\[P\d+\]", "", prediction, flags=re.I))
    q_terms = set(q_words) - STOP
    cited = {p["label"] for p in citations}
    cited_terms = set()
    q_cover = []
    for para in context:
        terms = set(words(para["text"]))
        q_cover.append(coverage(q_terms, terms))
        if para["label"] in cited:
            cited_terms.update(terms)
    return dict(zip(FEATURES, (int(insufficient), int(malformed), int(finish_reason == "length"),
                               math.log1p(len(q_words)), math.log1p(len(p_words)),
                               int(bool(q_words) and q_words[0] in YES_NO), len(cited),
                               max(q_cover, default=0.0), coverage(set(p_words) - STOP, cited_terms))))


def group_keys(dataset, dense):
    if dataset == "qasper":
        papers = {p["document"] for p in dense["context"]}
        assert len(papers) == 1 and None not in papers
        return sorted(papers)
    prefix, suffix = dense["question_id"].split("__")
    ids = suffix.split("_")
    assert prefix[0] == str(len(ids)) and all(s.isdigit() for s in ids)
    return ids


def assign_groups(rows):
    # Linking rows through all shared identifiers also captures transitive overlap.
    neighbors = defaultdict(set)
    for row in rows:
        for key in row["group_keys"]:
            neighbors[key].add(row["id"])
    by_id = {r["id"]: r for r in rows}
    remaining = set(by_id)
    components = []
    while remaining:
        start = min(remaining)
        component = set()
        stack = [start]
        while stack:
            qid = stack.pop()
            if qid in component:
                continue
            component.add(qid)
            for key in by_id[qid]["group_keys"]:
                stack.extend(neighbors[key] - component)
        remaining -= component
        components.append(sorted(component))
    sizes = [0] * N_FOLDS
    for group in sorted(components, key=lambda g: (-len(g), stable("fold:" + g[0]))):
        fold = min(range(N_FOLDS), key=lambda f: sizes[f])
        sizes[fold] += len(group)
        for qid in group:
            by_id[qid].update(group=group[0], fold=fold)
    for qids in neighbors.values():
        assert len({by_id[q]["fold"] for q in qids}) == 1
    return dict(groups=len(components), largest_group=max(map(len, components)),
                shared_keys=sum(len(v) > 1 for v in neighbors.values()), fold_sizes=sizes,
                group_size_distribution=dict(sorted(Counter(map(len, components)).items())))


def score(row, refs):
    return BASE["score"](row["prediction"], refs, SCORER)


def read_rows(dataset):
    folder = RUN / "creative/fallback/archive" / (dataset + "-answers")
    paths = {m: folder / (m + ".jsonl") for m in ("dense", "hyde")}
    arms = {m: BASE["indexed"](BASE["read"](p)) for m, p in paths.items()}
    with tarfile.open(RUN / "followups/answer-inputs.tgz") as bundle:
        member = f"runs/{dataset}-comparison-7417094/questions.jsonl"
        questions = BASE["indexed"](json.loads(line) for line in bundle.extractfile(member))
    assert len(questions) == 100 and questions.keys() == arms["dense"].keys() == arms["hyde"].keys()
    rows = []
    for qid in sorted(questions):
        d, h = arms["dense"][qid], arms["hyde"][qid]
        assert d["question"] == h["question"] == questions[qid]["question"]
        assert d["references"] == h["references"]
        assert d["method"] == "dense" and h["method"] == "hyde"
        x = features(d["question"], d["prediction"], d["insufficient"], d["raw_output"], d["finish_reason"],
                     d["context"], d["citations"])
        refs = d["references"]
        nonempty = [ref for ref in refs if SCORER["normalize"](ref)]
        assert nonempty
        for arm in (d, h):
            assert bool(arm["prediction"].strip()) != arm["insufficient"]
            assert all(abs(v - arm[k]) < 1e-12 for k, v in score(arm, refs).items())
        retry = d if h["insufficient"] else h
        dense_score, retry_score = score(d, refs), score(retry, refs)
        rows.append(dict(id=qid, group_keys=group_keys(dataset, d), features=x,
                         dense=dense_score, retry=retry_score, dense_abstains=d["insufficient"],
                         hyde_abstains=h["insufficient"], gain=retry_score["f1"] - dense_score["f1"],
                         dense_nonempty=score(d, nonempty), retry_nonempty=score(retry, nonempty)))
    return rows, {m: hashlib.sha256(p.read_bytes()).hexdigest() for m, p in paths.items()}


def fit(rows):
    x = np.array([[r["features"][k] for k in FEATURES] for r in rows])
    y = np.array([r["gain"] for r in rows])
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    z = (x - center) / scale
    coef = np.linalg.solve(z.T @ z + RIDGE * np.eye(len(FEATURES)), z.T @ (y - y.mean()))
    return dict(n=len(rows), intercept=y.mean().item(), mean=center.tolist(),
                scale=scale.tolist(), standardized_coefficients=coef.tolist())


def predict(x, model):
    return model["intercept"] + sum(
        (x[k] - mu) * coef / scale for k, mu, scale, coef in
        zip(FEATURES, model["mean"], model["scale"], model["standardized_coefficients"]))


def order(row, policy):
    x = row["features"]
    if policy == "learned":
        return (-row["oof_gain"],)
    if policy == "format_first":
        return (-x["invalid_json"], -x["abstention"])
    if policy == "abstention_then_low_coverage":
        return (-x["abstention"], x["best_question_coverage"], x["cited_prediction_coverage"])
    assert policy == "abstention_first"
    return (-x["abstention"],)


def allocate(folds, budget):
    if budget == "published":
        return [sum(r["dense_abstains"] for r in fold) for fold in folds]
    assert budget == "ten"
    exact = [10 * len(fold) / sum(map(len, folds)) for fold in folds]
    quotas = [math.floor(v) for v in exact]
    for i in sorted(range(N_FOLDS), key=lambda i: (quotas[i] - exact[i], i))[:10-sum(quotas)]:
        quotas[i] += 1
    return quotas


def assign_actions(folds, budget, policies):
    quotas = allocate(folds, budget)
    for fold, quota in zip(folds, quotas):
        for row in fold:
            row.setdefault("retry_probability", {})[budget] = {"random_expected": quota/len(fold)}
        for name in policies:
            if name == "random_expected":
                continue
            ranked = sorted(fold, key=lambda r: (*order(r, name), stable("tie:" + r["id"])))
            for i, row in enumerate(ranked):
                row["retry_probability"][budget][name] = int(i < quota)
    return quotas


def cluster_bootstrap(rows):
    group_ids = sorted({r["group"] for r in rows})
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(len(group_ids), np.full(len(group_ids), 1 / len(group_ids)), size=10000)
    group_index = {g:i for i, g in enumerate(group_ids)}
    weights = counts[:, [group_index[r["group"]] for r in rows]].astype(float)
    weights /= weights.sum(axis=1)[:, None]
    return weights


def summarize(rows, budget, policies, weights):
    methods = {}
    outcomes = {}
    for name in policies:
        p = np.array([r["retry_probability"][budget][name] for r in rows])
        def combined(metric, suffix=""):
            d = np.array([r["dense" + suffix][metric] for r in rows])
            h = np.array([r["retry" + suffix][metric] for r in rows])
            return d + p * (h - d)
        outcomes[name] = combined("f1")
        returned = p * [not r["hyde_abstains"] for r in rows]
        d_abstains = np.array([r["dense_abstains"] for r in rows])
        methods[name] = dict(f1=outcomes[name].mean().item(), exact_match=combined("exact_match").mean().item(),
                             f1_nonempty_aliases=combined("f1", "_nonempty").mean().item(),
                             abstentions=((1-returned)*d_abstains).sum().item(), returned=returned.sum().item(),
                             attempts=p.sum().item(), reader_calls=len(rows)+p.sum().item(),
                             retries_of_dense_answers=(p*(1-d_abstains)).sum().item())
    for name, f1 in outcomes.items():
        for ref in ("abstention_first", "random_expected"):
            diff = f1 - outcomes[ref]
            methods[name]["paired_vs_" + ref] = dict(delta_f1=diff.mean().item(),
                conditional_group_ci95=np.quantile(weights @ diff, [.025, .975]).tolist())
    return methods


def write_json(filename, data):
    (OUT / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    summary, models, all_rows = {}, {}, []
    policies = ("learned", "abstention_first", "format_first", "abstention_then_low_coverage", "random_expected")
    for dataset in ("musique", "qasper"):
        rows, digests = read_rows(dataset)
        grouping = assign_groups(rows)
        folds = [[r for r in rows if r["fold"] == i] for i in range(N_FOLDS)]
        fold_models = []
        for i, fold in enumerate(folds):
            train = [r for r in rows if r["fold"] != i]
            assert {r["group"] for r in train}.isdisjoint(r["group"] for r in fold)
            model = fit(train)
            fold_models.append(model)
            for r in fold:
                r["oof_gain"] = predict(r["features"], model)
        models[dataset] = dict(oof_by_test_fold=fold_models, fit_all_training=fit(rows))
        summary[dataset] = dict(source_sha256=digests, grouping=grouping, budgets={},
                                dense_f1=np.mean([r["dense"]["f1"] for r in rows]).item(),
                                signed_gain_counts=dict(Counter("gain" if r["gain"]>0 else "loss" if r["gain"]<0
                                                                else "tie" for r in rows)))
        weights = cluster_bootstrap(rows)
        for budget in ("published", "ten"):
            quotas = assign_actions(folds, budget, policies)
            methods = summarize(rows, budget, policies, weights)
            assert all(abs(m["attempts"]-sum(quotas)) < 1e-10 for m in methods.values())
            summary[dataset]["budgets"][budget] = dict(fold_quotas=quotas, methods=methods)
        fallback = json.loads((RUN / "creative/fallback/summary.json").read_text())["datasets"][dataset]["methods"]["fallback"]
        baseline = summary[dataset]["budgets"]["published"]["methods"]["abstention_first"]
        for metric in ("f1", "exact_match", "abstentions"):
            assert abs(baseline[metric] - fallback[metric]) < 1e-12
        assert all(r["retry_probability"]["published"]["abstention_first"] == r["dense_abstains"] for r in rows)
        all_rows.extend(dict(dataset=dataset, **r) for r in rows)
    write_json("models.json", dict(feature_order=FEATURES, ridge_penalty=RIDGE, datasets=models))
    write_json("summary.json", dict(canonical_scorer_sha256=SCORER_HASH, bootstrap_seed=SEED,
                                    group_bootstrap_draws=10000, new_model_calls=0, datasets=summary))
    with (OUT / "decisions.jsonl").open("w", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    for dataset, result in summary.items():
        for budget, b in result["budgets"].items():
            print(dataset, budget, {k:round(v["f1"], 5) for k,v in b["methods"].items()},
                  b["methods"]["learned"]["paired_vs_abstention_first"])


if __name__ == "__main__":
    main()
