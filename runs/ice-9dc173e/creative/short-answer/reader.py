"""Fresh 2x2 reader prompts over frozen MuSiQue train contexts on local vLLM."""
import concurrent.futures
import json
from pathlib import Path
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "followups"))
import answer_control as pinned

ADDITION = ('In the answer field, give only the shortest entity, name, date, number, or phrase '
            'that answers the question, without a sentence, restatement, or citations.')
HASHES = {
    "dense": "ecc064e0de11efdd826ddab819a0895ed852ba35085f51c0b6cd1f49c959d741",
    "hyde": "7e9f4a896cd84ba279f0e7b2dd62950f1989386983ee772b743523e5a7494660",
}


def prepare():
    source = Path("runs/musique-answers")
    manifest_file = Path("runs/musique-comparison-7417094/manifest.json")
    manifest = json.loads(manifest_file.read_bytes())
    ids = manifest["selected_ids"]
    assert len(set(ids)) == len(ids) == 100 and manifest["source"]["split"] == "train"
    code, canonical_hash = pinned.canonical(Path("."))
    config = json.loads((source / "answer_config.json").read_bytes())
    assert config["prompt"] == code["PROMPTS"]["musique"] and config["schema"] == code["SCHEMA"]
    assert config["temperature"] == 0 and config["max_tokens"] == 256
    assert config["model"] == "google/gemma-3-4b-it" and config["revision"] == "093f9f388b31de276ce2de164bdc2081324b9767"
    cases = {}
    for method, expected_hash in HASHES.items():
        archive = source / f"{method}.jsonl"
        assert pinned.sha(archive.read_bytes()) == expected_hash
        saved = pinned.indexed(pinned.read(archive))
        assert set(saved) == set(ids)
        for qid in ids:
            row = saved[qid]
            assert row["method"] == method
            assert [p["label"] for p in row["context"]] == [f"P{i}" for i in range(1, len(row["context"]) + 1)]
            cases[qid, method] = {"question": row["question"], "context": pinned.context_bytes(row["context"])}
        del saved
    assert all(cases[qid, "dense"]["question"] == cases[qid, "hyde"]["question"] for qid in ids)
    tasks = [(qid, method, arm) for qid in ids for method in HASHES for arm in ("original", "short")]
    random.Random(713).shuffle(tasks)
    return config, cases, tasks, {"archives_sha256": HASHES, "manifest_sha256": pinned.sha(manifest_file.read_bytes()),
                                 "canonical_sha256": canonical_hash, "instruction": ADDITION, "answer_config": config,
                                 "dataset": "exploratory MuSiQue train", "order_seed": 713, "workers": 6}


def request(url, config, case, key):
    qid, method, arm = key
    original = config["prompt"].format(**case)
    prompt = original if arm == "original" else original + "\n\n" + ADDITION
    payload = {"model": config["model"], "temperature": config["temperature"], "max_tokens": config["max_tokens"],
               "messages": [{"role": "user", "content": prompt}],
               "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": config["schema"]}}}
    response = pinned.api(url + "/v1/chat/completions", payload)
    return {"question_id": qid, "method": method, "arm": arm, "context_sha256": pinned.sha(case["context"]),
            "original_prompt_sha256": pinned.sha(original), "prompt_sha256": pinned.sha(prompt), "response": response}


def main(url, output):
    assert url.startswith("http://127.0.0.1:")
    config, cases, tasks, metadata = prepare()
    version = pinned.api(url + "/version")
    models = pinned.api(url + "/v1/models")
    assert version["version"] == config["vllm_version"] and config["model"] in {m["id"] for m in models["data"]}
    output.mkdir()
    (output / "provenance.json").write_text(json.dumps({**metadata, "version": version, "models": models}, indent=2))
    with (output / "responses.jsonl").open("x") as out, concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(request, url, config, cases[qid, method], (qid, method, arm)) for qid, method, arm in tasks]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            out.write(json.dumps(future.result()) + "\n")
            out.flush()
            if i % 25 == 0:
                print(f"{i}/{len(tasks)} completions", flush=True)
    subprocess.run([sys.executable, "-B", str(HERE / "score.py"), str(output), "runs/musique-answers"], check=True)
    post_run = HERE / "post-run.sh"
    if post_run.is_file():
        subprocess.run(["bash", str(post_run), url, str(output)], check=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
