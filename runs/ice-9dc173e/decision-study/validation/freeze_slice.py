"""Freeze the requested development IDs before scoring or retrieval."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PIN = "9dc173e6c73febdfb0e7d18483685bfad68041a2"
SALT = "stage-b-dev-v1/"


def git_file(path):
    return subprocess.check_output(["git", "show", f"{PIN}:{path}"], cwd=HERE)


def key(qid):
    return hashlib.sha256((SALT + qid).encode()).hexdigest()


selection = {"commit": PIN, "salt": SALT, "sha256_source_code": {}}
for mod in ["__init__", "data", "dense", "qasper", "evaluation", "artifacts", "retrieval", "utils"]:
    name = f"src/hyde_align/{mod}.py"
    selection["sha256_source_code"][name] = hashlib.sha256(git_file(name)).hexdigest()
for ds, train_dir in [("musique", "milestone-100"), ("qasper", "qasper-100")]:
    raw = git_file(f"results/heldout-{ds}-500/manifest.json")
    dev = json.loads(raw)
    train = json.loads(git_file(f"results/{train_dir}/manifest.json"))
    ids = dev["selected_ids"]
    assert len(ids) == len(set(ids)) == 500
    assert len(train["selected_ids"]) == 100 and not set(ids) & set(train["selected_ids"])
    ranked = sorted(ids, key=lambda q: (key(q), q))
    if ds == "musique":
        ranked = [q for h in (2, 3, 4) for q in [x for x in ranked if x.startswith(f"{h}hop")][:20]]
        assert set(Counter(q[:4] for q in ranked).values()) == {20}
    chosen = ranked[:60]
    assert len(chosen) == 60
    selection[ds] = {"selected_ids": chosen, "train_ids": train["selected_ids"], "source": dev["source"],
                     "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                     "content_hashes": {q: dev["selected_content_sha256"][q] for q in chosen}}
(HERE / "frozen.json").write_text(json.dumps(selection, indent=2), encoding="utf8")
