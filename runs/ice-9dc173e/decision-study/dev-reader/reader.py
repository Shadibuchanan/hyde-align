"""Evaluate the frozen five-paragraph policy on ordinary MiniLM development pools."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent / "validation"
TRAIN = runpy.run_path(str(HERE.parent / "panel-reader/reader.py"))
ac = TRAIN["ac"]
DATASETS, ARMS = TRAIN["DATASETS"], TRAIN["ARMS"]


def prepare():
    frozen_path = VALIDATION / "frozen.json"
    plan = json.loads(frozen_path.read_bytes())
    code, scorer_hash = ac.canonical(HERE)
    hashes = dict(frozen_slice=ac.sha(frozen_path.read_bytes()), canonical_scorer=scorer_hash)
    configs, tasks, examples = {}, {}, {}
    for ds in DATASETS:
        context_file = VALIDATION / (ds + ".jsonl")
        choices_file = HERE / "inputs" / ds / "decisions.jsonl"
        if not choices_file.is_file():
            choices_file = VALIDATION / ds / "decisions.jsonl"
        audit = json.loads((VALIDATION / (ds + "-audit.json")).read_bytes())
        config = TRAIN["FOLLOW"] / "answer-results" / ds / "control_config.json"
        cfg = json.loads(config.read_bytes())["answer_config"]
        configs[ds] = cfg
        assert cfg["prompt"] == code["PROMPTS"][ds] and cfg["schema"] == code["SCHEMA"]
        assert (cfg["model"], cfg["revision"], cfg["temperature"], cfg["max_tokens"]) == (
            "google/gemma-3-4b-it", TRAIN["PIN"], 0, 256)
        hashes[ds + "_reader_config"] = ac.sha(config.read_bytes())
        hashes[ds + "_choices"] = ac.sha(choices_file.read_bytes())
        hashes[ds + "_contexts"] = ac.sha(context_file.read_bytes())
        assert hashes[ds + "_contexts"] == audit["sha256_output"]
        rows = ac.indexed(ac.read(context_file))
        choices = ac.indexed(ac.read(choices_file))
        assert rows.keys() == choices.keys() == set(plan[ds]["selected_ids"]) and len(rows) == 60
        assert not rows.keys() & set(plan[ds]["train_ids"]) and audit["train_question_overlap"] == 0
        for i, qid in enumerate(sorted(rows)):
            row, choice = rows[qid], choices[qid]
            examples[ds, qid] = row
            assert choice["dataset"] == ds and choice["model"] == "gpt-4.1-mini-2025-04-14"
            ctx = row["context"]
            ids = [p["paragraph_id"] for p in ctx]
            chosen = set(choice["selected_ids"])
            assert len(set(ids)) == len(ids) == len(choice["display_order"]) == 10 and set(ids) == set(choice["display_order"])
            assert len(chosen) == len(choice["selected_ids"]) == 5 and chosen <= set(ids)
            assert ctx == sorted(ctx, key=lambda p: (-p["score"], p["idx"]))
            if choice["used_bypass"]:
                assert chosen == set(ids[:5])
            for arm in (ARMS if i % 2 == 0 else reversed(ARMS)):
                five = ctx[:5] if arm == "first_five" else [p for p in ctx if p["paragraph_id"] in chosen]
                paragraphs = [dict(title=p["title"], text=p["text"], label=f"P{j}") for j,p in enumerate(five, 1)]
                ctx_text = ac.context_bytes(paragraphs)
                prompt = cfg["prompt"].format(question=row["question"], context=ctx_text)
                key = (ds, qid, ac.sha(prompt))
                selected_ids = [p["paragraph_id"] for p in five]
                if key in tasks:
                    assert tasks[key]["paragraph_ids"] == selected_ids
                    tasks[key]["arms"].append(arm)
                else:
                    tasks[key] = dict(dataset=ds, question_id=qid, arms=[arm], prompt_sha256=key[2], prompt=prompt,
                                      context_sha256=ac.sha(ctx_text), paragraph_ids=selected_ids)
    assert len(examples) == 120 and sum(len(t["arms"]) for t in tasks.values()) == 240
    return tasks, configs, hashes, examples


def main(url, out):
    assert url.startswith("http://127.0.0.1:")
    tasks, configs, hashes, _ = prepare()
    version, models = ac.api(url + "/version"), ac.api(url + "/v1/models")
    assert all(version["version"] == c["vllm_version"] for c in configs.values())
    assert configs["musique"]["model"] in {m["id"] for m in models["data"]}
    provenance = dict(input_sha256=hashes, reader_configs=configs, version=version, models=models)
    out.mkdir(exist_ok=True)
    meta = out / "provenance.json"
    if meta.exists():
        assert json.loads(meta.read_bytes())["input_sha256"] == hashes
    else:
        meta.write_text(json.dumps(provenance, indent=2) + "\n")
    path = out / "responses.jsonl"
    rows = ac.read(path) if path.exists() else []
    done = {TRAIN["request_key"](r) for r in rows}
    assert len(done) == len(rows) and done <= tasks.keys()
    pending = [t for k,t in tasks.items() if k not in done]
    print(f"{len(pending)} remaining, {len(tasks)} unique prompts", flush=True)
    with path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(6) as pool:
        for n,r in enumerate(pool.map(lambda t: TRAIN["generate"](t, configs[t["dataset"]], url), pending), len(done)+1):
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")
            stream.flush()
            if n % 25 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)}", flush=True)
    assert len(ac.read(path)) == len(tasks)
    (out / "complete.json").write_text(json.dumps(dict(physical_generations=len(tasks), arm_outcomes=240,
                                                        responses_sha256=ac.sha(path.read_bytes()))) + "\n")


if __name__ == "__main__":
    output = Path(sys.argv[2])
    main(sys.argv[1], output)
    subprocess.run([sys.executable, "-B", str(HERE / "score.py"), str(output)], check=True)
