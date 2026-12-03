"""Generate and score paired, retrieval-ordered five-paragraph Gemma prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import sqlite3

import numpy as np
from policy import DATASETS, OUT, TRAIN, ac, inputs, require, write_json
from compare import costs
from evaluate import metrics, bootstrap as evidence_interval
from score import bootstrap as answer_weights


def prompts(rows, decisions, configs):
    by_key = {(d["dataset"], d["question_id"]): d for d in decisions}
    require(len(decisions) == len(by_key) and by_key.keys() == rows.keys(), "Decision cohort differs")
    tasks = {}
    for i, (key, row) in enumerate(sorted(rows.items())):
        ds, q = key
        ctx = row["context"]
        selected = set(by_key[key]["selected_ids"])
        arms = {"first_five": ctx[:5], "selected_five": [p for p in ctx if p["paragraph_id"] in selected]}
        order = list(arms) if i % 2 == 0 else reversed(arms)
        for arm in order:
            five = arms[arm]
            require(len(five) == 5, "Both reader arms require five paragraphs")
            text = ac.context_bytes(five)
            prompt = configs[ds]["prompt"].format(question=row["question"], context=text)
            k = (ds, q, ac.sha(prompt))
            ids = [p["paragraph_id"] for p in five]
            if k in tasks:
                require(ids == tasks[k]["paragraph_ids"], "Two distinct contexts share a prompt")
                tasks[k]["arms"].append(arm)
            else:
                tasks[k] = dict(dataset=ds, question_id=q, prompt_sha256=k[2], prompt=prompt,
                                paragraph_ids=ids, context_sha256=ac.sha(text), arms=[arm])
    return tasks


def prepare():
    policy, rows, hashes, cases = inputs()
    require(json.loads((OUT / "input_hashes.json").read_bytes()) == hashes, "Confirmation export differs")
    decisions = ac.read(OUT / "decisions.jsonl")
    by_key = {(d["dataset"], d["question_id"]): d for d in decisions}
    for c in cases:
        d = by_key[c.dataset, c.question_id]
        require((d["prompt_hash"], d["model"], d["display_order"]) ==
                (c.prompt_hash, policy["model"], c.display_order), "Selected model or request changed")
        labels = d["returned_labels"]
        if d["used_bypass"]:
            require(d["selected_ids"] == c.first, "Unexpected fallback")
        else:
            require(isinstance(labels, list) and len(set(labels)) == len(labels) == 5 and all(
                type(i) is int and 1 <= i <= 10 for i in labels) and
                d["selected_ids"] == [c.display_order[i-1] for i in labels], "Selection and returned labels disagree")
    hashes.update(policy=ac.sha((OUT / "policy.json").read_bytes()), decisions=ac.sha((OUT / "decisions.jsonl").read_bytes()))
    tasks = prompts(rows, decisions, policy["reader_configs"])
    return policy, rows, decisions, hashes, tasks


def generate(tasks, configs, hashes, folder, url):
    folder.mkdir(exist_ok=True)
    path = folder / "provenance.json"
    require(url.startswith("http://127.0.0.1:"), "Expected a loopback Gemma endpoint")
    version, models = ac.api(url + "/version"), ac.api(url + "/v1/models")
    require(version["version"] == configs["musique"]["vllm_version"] and
            configs["musique"]["model"] in {m["id"] for m in models["data"]}, "Gemma endpoint differs")
    meta = dict(input_sha256=hashes, configs=configs, version=version, models=models)
    if path.exists():
        previous = json.loads(path.read_bytes())
        require(all(previous[k] == meta[k] for k in ("input_sha256", "configs", "version")), "Reader resume provenance differs")
    else:
        write_json(path, meta)
    with closing(sqlite3.connect(folder / "completions.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS completions (ds TEXT, q TEXT, prompt TEXT, result TEXT, PRIMARY KEY(ds,q,prompt))")
        saved = {tuple(r) for r in db.execute("SELECT ds,q,prompt FROM completions")}
        require(saved <= tasks.keys(), "Checkpoint contains unknown reader prompts")
        todo = [task for k, task in tasks.items() if k not in saved]
        print(f"{len(todo)} pending, {len(saved)} saved", flush=True)
        with ThreadPoolExecutor(6) as pool:
            for i, r in enumerate(pool.map(lambda t: TRAIN["generate"](t, configs[t["dataset"]], url), todo), 1):
                db.execute("INSERT INTO completions VALUES (?,?,?,?)", (*TRAIN["request_key"](r), json.dumps(r)))
                db.commit()
                if i % 25 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)} new prompts", flush=True)


def score(rows, decisions, tasks, responses, policy, hashes):
    code, _ = ac.canonical(OUT.parent)
    by_key = {TRAIN["request_key"](r): r for r in responses}
    require(len(by_key) == len(responses) == len({r["completion"]["id"] for r in responses})
            and by_key.keys() == tasks.keys(), "Missing or duplicated reader responses")
    output = {k: dict(dataset=k[0], question_id=k[1], group=r["group"]) for k, r in rows.items()}
    for k, task in tasks.items():
        result, row = by_key[k], rows[k[:2]]
        require(all(result[n] == task[n] for n in ("arms","paragraph_ids","context_sha256")), "Reader task changed")
        response = result["completion"]
        choice = response["choices"][0]
        require(response["model"] == policy["reader_configs"][k[0]]["model"] and
                choice["finish_reason"] in ("length", "stop"), "Unexpected completion metadata")
        obj, invalid = ac.parse_output(choice["message"]["content"])
        prediction = "" if obj["insufficient"] else obj["answer"]
        ids = {p["idx"] for p in row["context"] if p["paragraph_id"] in task["paragraph_ids"]}
        evidence = metrics(ids, [set(s) for s in row["gold_sets"]])
        outcome = dict(**ac.score(prediction, row["references"], code), **evidence, prediction=prediction,
                       insufficient=obj["insufficient"], invalid_json=invalid, paragraph_ids=task["paragraph_ids"],
                       prompt_sha256=k[-1], prompt_tokens=response["usage"]["prompt_tokens"],
                       completion_tokens=response["usage"]["completion_tokens"])
        for arm in task["arms"]:
            output[k[:2]][arm] = outcome
    summary = dict(model=policy["model"], input_sha256=hashes, unique_reader_prompts=len(tasks),
                   arm_outcomes=2 * len(rows), datasets={})
    for ds in DATASETS:
        local = [output[k] for k in sorted(output) if k[0] == ds]
        groups = [r["group"] for r in local]
        weights = answer_weights(local)
        arms, deltas = {}, {}
        for arm in ("first_five", "selected_five"):
            arms[arm] = {m: float(np.mean([r[arm][m] for r in local])) for m in (
                "complete", "recall", "f1", "exact_match", "insufficient", "invalid_json", "prompt_tokens", "completion_tokens")}
        for metric in ("complete", "recall", "f1", "exact_match", "insufficient"):
            values = [float(r["selected_five"][metric]) - float(r["first_five"][metric]) for r in local]
            ci = (evidence_interval(values, groups) if metric in ("complete", "recall") else
                  np.quantile(weights @ np.array(values), [.025, .975]).tolist())
            deltas[metric] = dict(delta=float(np.mean(values)), ci95=ci,
                                  increases=sum(x > 1e-12 for x in values), decreases=sum(x < -1e-12 for x in values))
        receipts = [r for r in decisions if r["dataset"] == ds]
        usages = [r["usage"] for r in receipts]
        gpt = policy["policy"] == "gpt"
        cost = costs(usages if gpt else [], [] if gpt else usages)[policy["policy"]]
        cost["selector_usd_per_question"] = cost["selector_usd"] / len(local)
        summary["datasets"][ds] = dict(questions=len(local), groups=len(set(groups)), arms=arms,
                selected_minus_first=deltas, selector_cost_from_saved_responses=cost,
                selector_fallbacks=sum(r["used_bypass"] for r in receipts))
    return summary, [output[k] for k in sorted(output)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "score"))
    parser.add_argument("--url")
    args = parser.parse_args()
    policy, rows, decisions, hashes, tasks = prepare()
    folder = OUT / "reader"
    if args.action == "preflight":
        print(f"{len(rows)} questions, {len(tasks)} unique prompts, {2 * len(rows)} arm outcomes.")
        return
    if args.action == "run":
        require(args.url is not None, "Pass --url for the pinned local Gemma endpoint")
        generate(tasks, policy["reader_configs"], hashes, folder, args.url)
    meta = json.loads((folder / "provenance.json").read_bytes())
    require(meta["input_sha256"] == hashes and meta["configs"] == policy["reader_configs"], "Reader provenance differs")
    with closing(sqlite3.connect((folder / "completions.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        responses = [json.loads(r[0]) for r in db.execute("SELECT result FROM completions")]
    summary, outcomes = score(rows, decisions, tasks, responses, policy, hashes)
    write_json(folder / "summary.json", summary)
    (folder / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in outcomes), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
