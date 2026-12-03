"""Run paired five-paragraph Gemma reads on archived Stage-A-filtered evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError

HERE = Path(__file__).resolve().parent
FOLLOW = HERE.parents[1] / "followups"
sys.path.insert(0, str(FOLLOW))
import answer_control as ac

DATASETS = ("musique", "qasper")
ARMS = ("first_five", "panel_five")
PIN = "093f9f388b31de276ce2de164bdc2081324b9767"


def prepare(pool="filtered"):
    assert pool in {"filtered", "dense"}
    panel = HERE.parent / "panel"
    decisions_path = (panel if pool == "filtered" else panel / "dense") / "decisions.jsonl"
    decisions = ac.read(decisions_path)
    by_key = {(r["dataset"], r["question_id"]): r for r in decisions}
    assert len(by_key) == len(decisions) == 200
    code, source_hash = ac.canonical(HERE)
    inputs = {"panel_decisions": ac.sha(decisions_path.read_bytes()), "canonical_scorer": source_hash}
    tasks, configs, archived = {}, {}, {}
    for ds in DATASETS:
        folder = FOLLOW / "answer-results" / ds
        config_path = folder / "control_config.json"
        cfg = json.loads(config_path.read_text(encoding="utf-8"))["answer_config"]
        assert (cfg["model"], cfg["revision"], cfg["vllm_version"], cfg["temperature"], cfg["max_tokens"]) == (
            "google/gemma-3-4b-it", PIN, "0.10.1.1", 0, 256)
        assert cfg["prompt"] == code["PROMPTS"][ds] and cfg["schema"] == code["SCHEMA"]
        configs[ds] = cfg
        path = folder / "answers.jsonl"
        inputs[ds + "_control_config"] = ac.sha(config_path.read_bytes())
        filtered = ac.indexed(r for r in ac.read(path) if r["arm"] == "filtered")
        inputs[ds + "_filtered_archive"] = ac.sha(path.read_bytes())
        sources = filtered
        if pool == "dense":
            archive = HERE.parents[1] / "creative/fallback/archive" / (ds + "-answers") / "dense.jsonl"
            if not archive.is_file():
                archive = Path("runs") / (ds + "-answers") / "dense.jsonl"
            sources = ac.indexed(ac.read(archive))
            inputs[ds + "_dense_archive"] = ac.sha(archive.read_bytes())
        assert len(sources) == 100 and sources.keys() == filtered.keys() == {q for d, q in by_key if d == ds}
        for i, (qid, row) in enumerate(sorted(sources.items())):
            key = (ds, qid)
            assert row["question"] == filtered[qid]["question"] and row["references"] == filtered[qid]["references"]
            archived[key] = dict(row, gold_sets=filtered[qid]["gold_sets"])
            decision = by_key[key]
            ctx = row["context"]
            ids = [p["paragraph_id"] for p in ctx]
            chosen = set(decision["selected_ids"])
            assert list(range(1, 11)) == [p["rank"] for p in ctx]
            assert len(set(ids)) == len(ids) == len(decision["display_order"]) == 10
            assert set(ids) == set(decision["display_order"])
            assert len(chosen) == len(decision["selected_ids"]) == 5 and chosen <= set(ids)
            if pool == "filtered":
                assert ac.sha(ac.context_bytes(ctx)) == row["context_sha256"]
            else:
                assert row["method"] == "dense"
            arms = ARMS if i % 2 == 0 else reversed(ARMS)
            for arm in arms:
                paragraphs = ctx[:5] if arm == "first_five" else [p for p in ctx if p["paragraph_id"] in chosen]
                five = [dict(p, label=f"P{j}") for j, p in enumerate(paragraphs, 1)]
                context_text = ac.context_bytes(five)
                prompt = cfg["prompt"].format(question=row["question"], context=context_text)
                ph = ac.sha(prompt)
                k = (ds, qid, ph)
                if k in tasks:
                    assert tasks[k]["paragraph_ids"] == [p["paragraph_id"] for p in five]
                    tasks[k]["arms"].append(arm)
                    continue
                tasks[k] = dict(dataset=ds, question_id=qid, arms=[arm], prompt_sha256=ph, prompt=prompt,
                                context_sha256=ac.sha(context_text), paragraph_ids=[p["paragraph_id"] for p in five])
    assert sum(len(t["arms"]) for t in tasks.values()) == 400
    return configs, inputs, tasks, archived


def generate(task, cfg, url):
    payload = dict(model=cfg["model"], temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
                   messages=[dict(role="user", content=task["prompt"])],
                   response_format=dict(type="json_schema", json_schema=dict(name="answer", schema=cfg["schema"])))
    start = time.monotonic()
    for attempt in range(3):
        try:
            obj = ac.api(url + "/v1/chat/completions", payload)
            break
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code < 500:
                raise
            time.sleep(2 ** attempt)
    choice = obj["choices"][0]
    assert obj["model"] == cfg["model"] and isinstance(choice["message"]["content"], str)
    return dict({k:v for k,v in task.items() if k != "prompt"}, completion=obj,
                seconds=time.monotonic()-start)


def request_key(row):
    return row["dataset"], row["question_id"], row["prompt_sha256"]


def main(url, out, pool="filtered"):
    assert url.startswith("http://127.0.0.1:")
    configs, inputs, tasks, _ = prepare(pool)
    version, models = ac.api(url + "/version"), ac.api(url + "/v1/models")
    assert version["version"] == configs["musique"]["vllm_version"]
    assert configs["musique"]["model"] in {m["id"] for m in models["data"]}
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(pool=pool, input_sha256=inputs, reader_config=configs, version=version, models=models)
    manifest = out / "provenance.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        assert all(saved[k] == meta[k] for k in ("input_sha256", "reader_config", "version"))
    else:
        manifest.write_text(json.dumps(meta, indent=2) + "\n")
    outpath = out / "responses.jsonl"
    completed = ac.read(outpath) if outpath.exists() else []
    seen = {request_key(r) for r in completed}
    assert len(seen) == len(completed) and seen <= tasks.keys()
    todo = [t for k, t in tasks.items() if k not in seen]
    print(f"{len(seen)} saved, {len(todo)} remaining, {len(tasks)} unique prompts", flush=True)
    with outpath.open("a", encoding="utf-8") as writer, ThreadPoolExecutor(6) as pool:
        for n, result in enumerate(pool.map(lambda t: generate(t, configs[t["dataset"]], url), todo), len(seen)+1):
            writer.write(json.dumps(result, ensure_ascii=False) + "\n")
            writer.flush()
            if n % 25 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)}", flush=True)
    assert len(ac.read(outpath)) == len(tasks)
    (out / "complete.json").write_text(json.dumps(dict(arm_results=400, unique_requests=len(tasks),
                                                     responses_sha256=ac.sha(outpath.read_bytes()))) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.url, args.out)
    dense_hook = HERE / "run_dense.py"
    if dense_hook.is_file() and (HERE / f"ready-{args.out.name}").is_file():
        process = subprocess.run([sys.executable, "-B", str(dense_hook), args.url,
                                  str(args.out.parent / (args.out.name + "-dense"))], check=False)
        if process.returncode:
            print(f"Dense panel reader exited with status {process.returncode}", file=sys.stderr)
