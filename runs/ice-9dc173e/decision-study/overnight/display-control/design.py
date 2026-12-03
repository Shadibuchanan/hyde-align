"""Freeze 32 rotated, relabeled requests using only the archived request IDs to sample."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = ROOT.parent
ORIGINAL = ROOT / "local-selector"
BASE = runpy.run_path(str(ORIGINAL / "design.py"))
sha = BASE["sha"]
rows = BASE["rows"]
SALT = "display-rotation-v1/"


def save(path, value):
    for attempt in range(8):
        try:
            return BASE["save"](path,value)
        except PermissionError:
            if attempt==7:
                raise
            time.sleep(.1*(attempt+1))


def frozen():
    strata = defaultdict(list)
    for r in rows(ORIGINAL / "tasks.jsonl"):
        k = r["cohort"], r["dataset"], r["qid"]
        strata[k[:2]].append(k)
    assert len(strata) == 4 and all(len(set(v)) == 60 for v in strata.values())
    chosen = {k: sorted(v, key=lambda row: (hashlib.sha256((SALT + "/".join(row)).encode()).digest(), row[2]))[:8]
              for k, v in strata.items()}
    order = [chosen[k][i] for i in range(8) for k in sorted(chosen)]
    all_tasks, _ = BASE["freeze"]()
    originals = {(t["cohort"], t["dataset"], t["qid"]): t for t in all_tasks}
    tasks = []
    for c, ds, q in order:
        original = originals[c, ds, q]
        body = deepcopy(original["body"])
        old = json.loads(body["messages"][1]["content"])
        paragraphs = [dict(p, label=i) for i, p in enumerate(old["paragraphs"][5:] + old["paragraphs"][:5], 1)]
        new = dict(question=old["question"], paragraphs=paragraphs)
        body["messages"][1]["content"] = json.dumps(new, ensure_ascii=False)
        old_positions = original["displayed_positions"]
        new_positions = old_positions[5:] + old_positions[:5]
        assert set(old_positions) == set(new_positions) == set(range(10))
        for j, pos in enumerate(new_positions):
            assert (paragraphs[j]["title"], paragraphs[j]["text"]) == tuple(old["paragraphs"][old_positions.index(pos)][n] for n in ("title","text"))
        reverse = deepcopy(body)
        reverse["messages"][1]["content"] = original["body"]["messages"][1]["content"]
        assert reverse == original["body"]
        tasks.append(dict(cohort=c, dataset=ds, qid=q, body=body,
            body_sha256=hashlib.sha256(json.dumps(body).encode()).hexdigest(), displayed_positions=new_positions,
            original_body_sha256=original["body_sha256"], original_displayed_positions=old_positions))
    manifest = [{k:v for k,v in t.items() if k != "body"} for t in tasks]
    files = [HERE / "protocol.md", ORIGINAL / "tasks.jsonl", ORIGINAL / "frozen.json", ROOT / "second-reader/protocol.json"]
    config = dict(sample_salt=SALT, n=32, per_stratum=8, input_hashes={p.relative_to(STUDY).as_posix():sha(p) for p in files},
        ordered_manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest())
    if (HERE / "frozen.json").exists():
        assert json.loads((HERE / "frozen.json").read_bytes()) == config and rows(HERE / "tasks.jsonl") == manifest
    else:
        save(HERE / "tasks.jsonl", manifest)
        save(HERE / "frozen.json", config)
    return tasks


if __name__ == "__main__":
    print(len(frozen()), sha(HERE / "frozen.json"))
