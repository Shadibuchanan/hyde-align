"""Freeze and run the prespecified selector on the independently verified confirmation inputs."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
INPUTS = STUDY / "confirmation-inputs"
OUT = HERE / "results"
sys.path[:0] = [str(STUDY / part) for part in ("jev", "panel", "dev-reader")]
import evidence_selector as gpt
import selector as jev
from reader import TRAIN, ac

MODELS = {"gpt": gpt.MODEL, "jev": jev.MODEL}
DATASETS = ("musique", "qasper")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def policy_config(model):
    code, canonical = ac.canonical(HERE)
    configs = {}
    for ds in DATASETS:
        cfg = json.loads((TRAIN["FOLLOW"] / "answer-results" / ds / "control_config.json").read_bytes())["answer_config"]
        require(cfg["prompt"] == code["PROMPTS"][ds] and cfg["schema"] == code["SCHEMA"], "Reader schema or prompt changed")
        require((cfg["model"], cfg["revision"], cfg["vllm_version"], cfg["temperature"], cfg["max_tokens"]) ==
                ("google/gemma-3-4b-it", TRAIN["PIN"], "0.10.1.1", 0, 256), "Reader configuration changed")
        configs[ds] = cfg
    sources = ["confirmation/policy.py", "confirmation/answers.py", "confirmation/reader.sbatch",
               "panel/evidence_selector.py", "panel/evaluate.py", "jev/selector.py", "jev/compare.py",
               "panel-reader/reader.py", "dev-reader/score.py", "../followups/answer_control.py"]
    digests = {s: ac.sha((STUDY / s).read_bytes().replace(b"\r\n", b"\n")) for s in sources}
    return dict(policy=model, model=MODELS[model], blinding_salt="panel-v1", budget=5, candidates=10,
                fallback="first five in retrieval order", canonical_scorer=canonical, code_sha256=digests,
                reader_configs=configs)


def frozen_policy(directory):
    policy = json.loads((directory / "policy.json").read_bytes())
    require(policy == policy_config(policy["policy"]), "The selector or reader differs from the frozen policy")
    return policy


def request(ds, row, model):
    q = row["question_id"]
    ctx = row["context"]
    require(len(ctx) == len({p["paragraph_id"] for p in ctx}) == 10 and
            ctx == sorted(ctx, key=lambda p: (-p["score"], p["idx"])), f"{ds}/{q}: invalid ranked pool")
    displayed = sorted(ctx, key=lambda p: gpt.sha("panel-v1/" + ds + "/" + q + "/" + p["paragraph_id"]))
    state = json.dumps(dict(question=row["question"], paragraphs=[dict(label=i, title=p["title"], text=p["text"])
                       for i, p in enumerate(displayed, 1)]), ensure_ascii=False)
    if model == "jev":
        body = json.dumps(dict(model=jev.MODEL, state=state, questions={"evidence_set": jev.QUESTION}),
                          separators=(",", ":"), ensure_ascii=False)
    else:
        body = json.dumps(dict(model=gpt.MODEL, store=False, temperature=0, max_tokens=80,
                          messages=[dict(role="system", content=gpt.SYSTEM), dict(role="user", content=state)],
                          response_format=dict(type="json_schema", json_schema=dict(
                              name="evidence_set", strict=True, schema=gpt.SCHEMA))), ensure_ascii=False)
    return jev.Case(ds, q, [p["paragraph_id"] for p in displayed], [p["paragraph_id"] for p in ctx[:5]], {}, body)


def load_inputs(folder):
    plan = json.loads((folder / "frozen.json").read_bytes())
    require(plan["salt"] == "stage-b-confirmation-v1/", "Expected the confirmed fresh-slice protocol")
    rows, hashes = {}, {"frozen": ac.sha((folder / "frozen.json").read_bytes())}
    for ds in DATASETS:
        subprocess.run([sys.executable, "-B", str(folder / "verify_export.py"), "--transfer-only", ds], check=True)
        filepath = folder / (ds + ".jsonl")
        audit = json.loads((folder / (ds + "-audit.json")).read_bytes())
        digest = ac.sha(filepath.read_bytes())
        require(digest == audit["sha256_output"] and audit["sha256_source"] == plan[ds]["source"]["sha256"],
                ds + ": source or export digest mismatch")
        require((audit["model"], audit["revision"]) == ("sentence-transformers/all-MiniLM-L6-v2",
                "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"), ds + ": retriever pin differs")
        local = ac.indexed(ac.read(filepath))
        require(list(local) == plan[ds]["selected_ids"] and len(local) == 60, ds + ": wrong cohort")
        hashes[ds] = digest
        rows.update({(ds, q): r for q, r in local.items()})
    return rows, hashes


def request_live(case, model):
    if model == "jev":
        return jev.live_call(case)
    return gpt.call((case.dataset, case.question_id, case.body, case.display_order, case.first))


def validated(case, model, receipt):
    d = jev.decision(case, receipt) if model == "jev" else receipt
    require((d["dataset"], d["question_id"], d["model"], d["prompt_hash"], d["display_order"]) ==
            (case.dataset, case.question_id, MODELS[model], case.prompt_hash, case.display_order),
            "Selector result provenance differs")
    chosen = d["selected_ids"]
    require(len(set(chosen)) == len(chosen) == 5 and set(chosen) <= set(case.display_order)
            and (not d["used_bypass"] or chosen == case.first), "Invalid selected IDs")
    return d


def selection(cases, model, directory, call=None):
    decisions = {}
    checkpoint = directory / "receipts.sqlite3"
    mode = "rw" if call is None else "rwc"
    with closing(sqlite3.connect(checkpoint.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=180)) as db:
        if call is not None:
            db.execute("CREATE TABLE IF NOT EXISTS receipts (ds TEXT, q TEXT, digest TEXT, payload TEXT, PRIMARY KEY(ds,q))")
        for case in cases:
            key = case.dataset, case.question_id
            if call is not None:
                db.execute("BEGIN IMMEDIATE")
            record = db.execute("SELECT digest, payload FROM receipts WHERE ds=? AND q=?", key).fetchone()
            if record is None:
                require(call is not None, "Missing selector decision: " + str(key))
                receipt = call(case, model)
                db.execute("INSERT INTO receipts VALUES (?,?,?,?)", (*key, case.prompt_hash, json.dumps(receipt)))
                print(f"Saved {case.dataset}/{case.question_id}", flush=True)
            else:
                require(record[0] == case.prompt_hash, "Saved request hash differs for " + str(key))
                receipt = json.loads(record[1])
            db.commit()
            decisions[key] = validated(case, model, receipt)
        require(db.execute("SELECT count(*) FROM receipts").fetchone()[0] == len(cases), "Extraneous selector receipts")
    return decisions


def inputs(directory=OUT, folder=INPUTS):
    policy = frozen_policy(directory)
    rows, hashes = load_inputs(folder)
    cases = [request(ds, r, policy["policy"]) for (ds, _), r in rows.items()]
    return policy, rows, hashes, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sb = sub.add_parser("freeze")
    sb.add_argument("--model", choices=MODELS, required=True)
    sub.add_parser("select")
    args = parser.parse_args()
    if args.action == "freeze":
        OUT.mkdir(exist_ok=True)
        data = policy_config(args.model)
        path = OUT / "policy.json"
        if path.exists():
            require(json.loads(path.read_bytes()) == data, "Existing frozen policy differs")
        else:
            with path.open("x", encoding="utf8") as f:
                json.dump(data, f, indent=2)
        print(f"Frozen {data['model']}", flush=True)
        return
    policy, _, hashes, cases = inputs()
    path = OUT / "input_hashes.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == hashes, "Fresh export changed during selector run")
    else:
        write_json(path, hashes)
    rows = selection(cases, policy["policy"], OUT, request_live)
    tmp = OUT / "decisions.jsonl.tmp"
    tmp.write_text("".join(json.dumps(d) + "\n" for d in rows.values()), encoding="utf8")
    tmp.replace(OUT / "decisions.jsonl")


if __name__ == "__main__":
    main()
