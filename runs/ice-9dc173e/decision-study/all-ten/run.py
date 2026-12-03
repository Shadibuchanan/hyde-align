"""Compare a new all-ten Gemma answer with both frozen five-paragraph answers."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys
from contextlib import closing

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "confirmation"))
import answers as frozen
from policy import ac, require, write_json, TRAIN

OUTPUT = HERE / "outputs"


def responses(folder):
    url = (folder / "completions.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(url, uri=True)) as db:
        return [json.loads(value) for value, in db.execute("SELECT result FROM completions")]


def prepare():
    policy, rows, decisions, hashes, five_tasks = frozen.prepare()
    archive = frozen.OUT / "reader"
    prior_summary, prior_rows = frozen.score(rows, decisions, five_tasks, responses(archive), policy, hashes)
    saved = ac.read(archive / "per_question.jsonl")
    require(prior_rows == saved, "Archived five-paragraph answer scores failed to reproduce")
    hashes = dict(hashes, five_arm_outputs=ac.sha((archive/"per_question.jsonl").read_bytes()))
    tasks = {}
    for (ds,q), row in sorted(rows.items()):
        ctx = row["context"]
        ids = [p["paragraph_id"] for p in ctx]
        require(len(set(ids)) == len(ids) == 10 and ctx == sorted(ctx, key=lambda p: (-p["score"], p["idx"])), "Candidate pool or order changed")
        text = ac.context_bytes(ctx)
        prompt = policy["reader_configs"][ds]["prompt"].format(context=text, question=row["question"])
        key = (ds,q,ac.sha(prompt))
        require(key not in five_tasks, "All-ten prompt already exists among the five-paragraph arms")
        tasks[key] = dict(dataset=ds,question_id=q,arms=["all_ten"],paragraph_ids=ids,
                          context_sha256=ac.sha(text),prompt=prompt,prompt_sha256=key[2])
    require(len(tasks)==120, "Unexpected all-ten cohort")
    return policy, rows, hashes, tasks, prior_rows, prior_summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["preflight","run","score"])
    parser.add_argument("--url")
    args=parser.parse_args()
    policy, rows, hashes, tasks, prior, prior_summary=prepare()
    if args.action=="preflight":
        print("Verified 240 archived arm outcomes; 120 new all-ten prompts.")
        return
    configs=policy["reader_configs"]
    if args.action=="run":
        frozen.generate(tasks,configs,hashes,OUTPUT,args.url)
    meta=json.loads((OUTPUT/"provenance.json").read_bytes())
    require(meta["configs"]==configs and meta["input_sha256"]==hashes, "All-ten provenance changed")
    new=responses(OUTPUT)
    by={TRAIN["request_key"](r):r for r in new}
    require(set(by)==set(tasks) and len(new)==len({r["completion"]["id"] for r in new})==120, "Missing or duplicate responses")
    code,_=ac.canonical(HERE)
    for r in prior:
        ds,q=r["dataset"],r["question_id"]
        row=rows[ds,q]
        text=ac.context_bytes(row["context"])
        prompt=configs[ds]["prompt"].format(context=text,question=row["question"])
        key=(ds,q,ac.sha(prompt))
        result=by[key]
        require(all(result[k]==tasks[key][k] for k in ("context_sha256","paragraph_ids","arms")), "Reader context changed")
        resp=result["completion"]
        choice=resp["choices"][0]
        require(resp["model"]==configs[ds]["model"] and choice["finish_reason"] in ("length","stop"), "Unexpected completion")
        obj,invalid=ac.parse_output(choice["message"]["content"])
        pred="" if obj["insufficient"] else obj["answer"]
        r["all_ten"]=dict(**ac.score(pred,row["references"],code),prediction=pred,insufficient=obj["insufficient"],
                          invalid_json=invalid,prompt_tokens=resp["usage"]["prompt_tokens"],
                          completion_tokens=resp["usage"]["completion_tokens"],prompt_sha256=key[2])
    summary={}
    for ds in ("musique","qasper"):
        cohort=[r for r in prior if r["dataset"]==ds]
        weights=frozen.answer_weights(cohort)
        arms={a:{m:float(np.mean([r[a][m] for r in cohort])) for m in
                 ("f1","exact_match","insufficient","invalid_json","prompt_tokens","completion_tokens")}
              for a in ("first_five","selected_five","all_ten")}
        contrasts={}
        for a in ("selected_five","first_five"):
            contrasts[a]={}
            for m in ("f1","exact_match","insufficient","prompt_tokens","completion_tokens"):
                diff=np.array([float(r[a][m])-float(r["all_ten"][m]) for r in cohort])
                contrasts[a][m]=dict(delta=float(np.mean(diff)),ci95=np.quantile(weights@diff,[.025,.975]).tolist(),
                                     gains=int(sum(diff>1e-12)),losses=int(sum(diff< -1e-12)))
        summary[ds]=dict(questions=len(cohort),arms=arms,five_minus_ten=contrasts,
            selector_cost=prior_summary["datasets"][ds]["selector_cost_from_saved_responses"])
    write_json(OUTPUT/"summary.json",summary)
    (OUTPUT/"per_question.jsonl").write_text("".join(json.dumps(r)+"\n" for r in prior),encoding="utf8")
    print("Verified 120 all-ten completions and 360 scored outcomes.")


if __name__=="__main__":
    main()
