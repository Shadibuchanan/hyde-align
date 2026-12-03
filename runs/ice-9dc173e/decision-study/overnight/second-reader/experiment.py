"""Freeze balanced, paired Qwen requests and score their completed question blocks."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from fetch import FILES, MODEL, REV, ZIP, sha


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY.parent / "followups"))
import answer_control as ac

FOLDERS = {"dev": "validation", "confirmation": "confirmation-inputs"}
DATASETS = ("musique", "qasper")
CORE = ("first_five", "jev_map", "cross_encoder")
SALT = "qwen-reader-replay-v1/"
DEADLINE = "2026-12-01T16:04:00+00:00"
SERVER_ARGS = ["-ngl", "0", "-t", "4", "-tb", "4", "-c", "8192", "-b", "128", "-ub", "64", "-np", "1",
               "--no-context-shift", "--no-webui", "--no-warmup", "--host", "127.0.0.1", "--alias", MODEL]


def persist(path, value):
    data = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in value) if path.suffix == ".jsonl"
            else json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data.encode())
    temp.replace(path)


def plan():
    jev_file = HERE.parent / "decision/selections.jsonl"
    cross_file = HERE.parent / "rerank/selections.jsonl"
    configs_file = STUDY / "confirmation/results/policy.json"
    files = [jev_file, cross_file, configs_file]
    configs = json.loads(configs_file.read_bytes())["reader_configs"]
    selections = {}
    for label, path in [("jev_map", jev_file), ("cross_encoder", cross_file)]:
        for row in ac.read(path):
            if row.get("arm", label) == label:
                key = (row["cohort"], row["dataset"], row["qid"], label)
                assert key not in selections
                selections[key] = row["indices"]
    assert len(selections) == 480
    scorer, scorer_hash = ac.canonical(HERE)
    grouped = {}
    for cohort, folder in FOLDERS.items():
        for ds in DATASETS:
            path = STUDY / folder / (ds + ".jsonl")
            files.append(path)
            assert configs[ds]["schema"] == scorer["SCHEMA"] and configs[ds]["prompt"] == scorer["PROMPTS"][ds]
            rows = ac.read(path)
            grouped[cohort, ds] = sorted(rows, key=lambda r: ac.sha(SALT + cohort + "/" + ds + "/" + r["question_id"]))
            assert len(rows) == 60
    tasks = []
    for i in range(60):
        for cohort, ds in sorted(grouped, key=lambda k: ac.sha(SALT + str(i) + "/" + "/".join(k))):
            row = grouped[cohort, ds][i]
            q = row["question_id"]
            selected = {a: selections[cohort, ds, q, a] for a in CORE[1:]}
            selected.update(first_five=list(range(5)), all_ten=list(range(10)))
            for arm in sorted(selected, key=lambda a: ac.sha(SALT + cohort + "/" + ds + "/" + q + "/" + a)):
                positions = selected[arm]
                assert positions == sorted(set(positions)) and len(positions) == (10 if arm == "all_ten" else 5)
                paragraphs = [row["context"][j] for j in positions]
                ctx = ac.context_bytes(paragraphs)
                prompt = configs[ds]["prompt"].format(context=ctx, question=row["question"])
                tasks.append(dict(cohort=cohort, dataset=ds, qid=q, arm=arm, prompt=prompt, prompt_hash=ac.sha(prompt),
                    group=row["group"], refs=row["references"], indices=positions, paragraph_ids=[p["paragraph_id"] for p in paragraphs]))
    tasks.sort(key=lambda r: r["arm"] == "all_ten")
    recorded = [{k: v for k, v in r.items() if k not in ("prompt", "refs")} for r in tasks]
    config = dict(weight_file=MODEL, model_repo="Qwen/Qwen2.5-1.5B-Instruct-GGUF", revision=REV,
        quantization="Q4_K_M", build="ggml-org/llama.cpp b12870", files=FILES, server_args=SERVER_ARGS,
        user_prompt="canonical archived per-dataset template", schema=scorer["SCHEMA"], seed=9137,
        temperature=0, max_tokens=256, scorer_hash=scorer_hash, schedule_salt=SALT, deadline_utc=DEADLINE,
        input_hashes={p.relative_to(STUDY).as_posix(): sha(p) for p in files},
        ordered_task_hash=ac.digest(recorded), core_questions=240, core_arms=720,
        unique_core_prompts=len({r["prompt_hash"] for r in tasks if r["arm"] in CORE}),
        optional_all_ten_prompts=240)
    if (HERE / "protocol.json").exists():
        assert json.loads((HERE / "protocol.json").read_bytes()) == json.loads(json.dumps(config))
        assert ac.read(HERE / "tasks.jsonl") == recorded
    else:
        persist(HERE / "tasks.jsonl", recorded)
        persist(HERE / "protocol.json", config)
    return tasks, config, scorer


def score_blocks(tasks, completed, final=False):
    outcomes = defaultdict(dict)
    for task in tasks:
        result = completed.get(task["prompt_hash"])
        if result is not None:
            key = task["cohort"], task["dataset"], task["qid"], task["group"]
            outcomes[key][task["arm"]] = result["score"]
    rows = [dict(cohort=k[0], dataset=k[1], qid=k[2], group=k[3], arms=arms) for k, arms in outcomes.items()
            if set(CORE) <= arms.keys()]
    strata = {}
    for c in FOLDERS:
        for ds in DATASETS:
            subset = [r for r in rows if (r["cohort"], r["dataset"]) == (c, ds)]
            if not subset:
                continue
            stats = dict(complete_core_questions=len(subset), arms={}, paired={})
            strata[c + "/" + ds] = stats
            pairs = [(a, b) for a, b in ((CORE[1], CORE[0]), (CORE[2], CORE[0]), (CORE[1], CORE[2]))]
            for arm in (*CORE, "all_ten"):
                valid = [r for r in subset if arm in r["arms"]]
                if valid:
                    stats["arms"][arm] = dict(questions=len(valid), **{m: np.mean([r["arms"][arm][m] for r in valid])
                        for m in ("f1", "exact_match", "nonempty_reference_em", "insufficient", "invalid_json", "prompt_tokens")})
            for a, b in [*pairs, ("all_ten", CORE[1])]:
                valid = [r for r in subset if a in r["arms"] and b in r["arms"]]
                if not valid:
                    continue
                pair = stats["paired"][a + "_minus_" + b] = {"questions": len(valid)}
                groups, ids = np.unique([r["group"] for r in valid], return_inverse=True)
                for m in ("f1", "exact_match"):
                    delta = np.array([r["arms"][a][m] - r["arms"][b][m] for r in valid])
                    pair[m] = dict(delta=delta.mean(), wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()))
                    if final and len(groups) >= 2:
                        ix = np.random.default_rng(9137).integers(len(groups), size=(20000, len(groups)))
                        means = np.bincount(ids, weights=delta)[ix].sum(axis=1) / np.bincount(ids)[ix].sum(axis=1)
                        pair[m]["cluster_ci95"] = np.quantile(means, [.025, .975]).tolist()
    persist(HERE / "per_question.jsonl", rows)
    return dict(completed_question_blocks=len(rows), strata=strata)


if __name__ == "__main__":
    _, config, _ = plan()
    print(config["ordered_task_hash"], config["unique_core_prompts"])
