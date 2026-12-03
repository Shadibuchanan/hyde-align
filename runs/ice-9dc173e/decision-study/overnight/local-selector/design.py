"""Freeze a question-only constrained subset decision for the local Qwen model."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "second-reader"
STUDY = HERE.parents[1]
sys.path[:0] = [str(STUDY / n) for n in ("jev", "panel")] + [str(CORE)]
import selector as jev
from evidence_selector import SYSTEM
from fetch import MODEL, sha


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, value):
    text = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in value) if path.suffix == ".jsonl"
            else json.dumps(value, indent=2) + "\n")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(text.encode())
    tmp.replace(path)


SCHEMA = {"type": "object", "properties": {"evidence_set": {"type": "string", "enum": list(jev.OPTIONS)}},
          "required": ["evidence_set"], "additionalProperties": False}


def freeze():
    core_tasks = rows(CORE / "tasks.jsonl")
    ordered = list(dict.fromkeys((r["cohort"], r["dataset"], r["qid"]) for r in core_tasks))
    assert len(ordered) == 240 and all(len({k[:2] for k in ordered[i:i+4]}) == 4 for i in range(0, 240, 4))
    rerank = HERE.parent / "rerank/selections.jsonl"
    cross = {(r["cohort"], r["dataset"], r["qid"]): r["indices"] for r in rows(rerank)}
    files = [CORE / "protocol.json", CORE / "tasks.jsonl", rerank, HERE / "protocol.md"]
    tasks = {}
    labels = {}
    for cohort, folder, archive in [("dev", "validation", "jev/heldout"), ("confirmation", "confirmation-inputs", "confirmation/results")]:
        path = STUDY / archive / "decisions.jsonl"
        files.append(path)
        decisions = {(r["dataset"], r["question_id"]): r for r in rows(path)}
        for ds in ("musique", "qasper"):
            path = STUDY / folder / (ds + ".jsonl")
            files.append(path)
            for row in rows(path):
                q = row["question_id"]
                key = cohort, ds, q
                archived = decisions[ds, q]
                ctx = row["context"]
                ranked = [p["paragraph_id"] for p in ctx]
                order = sorted(range(10), key=lambda i: jev.sha("panel-v1/" + ds + "/" + q + "/" + ranked[i]))
                assert archived["display_order"] == [ranked[i] for i in order]
                state = json.dumps(dict(question=row["question"], paragraphs=[
                    dict(label=j, title=ctx[i]["title"], text=ctx[i]["text"]) for j, i in enumerate(order, 1)]), ensure_ascii=False)
                original = json.dumps(dict(model=jev.MODEL, state=state, questions={"evidence_set": jev.QUESTION}),
                                      separators=(",", ":"), ensure_ascii=False)
                assert jev.sha(original) == archived["prompt_hash"]
                body = dict(model=MODEL, seed=9137, temperature=0, max_tokens=64,
                            messages=[dict(role="system", content=SYSTEM), dict(role="user", content=state)],
                            response_format={"type":"json_schema","json_schema":{"name":"selection","schema":SCHEMA}})
                tasks[key] = dict(cohort=cohort, dataset=ds, qid=q, body=body, body_sha256=jev.sha(json.dumps(body)),
                                  original_jev_sha256=archived["prompt_hash"], displayed_positions=order)
                labels[key] = dict(group=row["group"], gold_sets=row["gold_sets"], source_ids=[p["idx"] for p in ctx],
                           first_five=list(range(5)), cross_encoder=cross[key],
                           jev_map=sorted(ranked.index(i) for i in archived["selected_ids"]))
    assert set(ordered) == tasks.keys() == cross.keys()
    tasks = [tasks[k] for k in ordered]
    manifest = [{k:v for k,v in t.items() if k != "body"} for t in tasks]
    config = dict(questions=240, balanced_blocks=60, max_tokens=64, options=len(jev.OPTIONS), temperature=0, seed=9137,
        input_sha256={p.relative_to(STUDY).as_posix(): sha(p) for p in files}, schema=SCHEMA, instructions=SYSTEM,
        ordered_tasks_sha256=jev.sha(json.dumps(manifest, sort_keys=True)))
    if (HERE / "frozen.json").exists():
        assert config == json.loads((HERE / "frozen.json").read_bytes()) and manifest == rows(HERE / "tasks.jsonl")
    else:
        save(HERE / "tasks.jsonl", manifest)
        save(HERE / "frozen.json", config)
    return tasks, labels


if __name__ == "__main__":
    tasks, _ = freeze()
    print(len(tasks), "verified original Jev request hashes and frozen Qwen requests", sha(HERE / "frozen.json"))
