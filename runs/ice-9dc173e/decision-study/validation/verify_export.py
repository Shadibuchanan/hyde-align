"""Verify the frozen slice and exports without scoring evidence or answers."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def verify(ds):
    frozen = json.loads((HERE / "frozen.json").read_bytes())
    plan = frozen[ds]
    path = HERE / f"{ds}.jsonl"
    audit = json.loads((HERE / f"{ds}-audit.json").read_bytes())
    exported = rows(path)
    assert audit["sha256_output"] == hashlib.sha256(path.read_bytes()).hexdigest()
    raw = (HERE / plan["source"]["filename"]).read_bytes()
    assert audit["sha256_source"] == plan["source"]["sha256"] == hashlib.sha256(raw).hexdigest()
    manifest = json.loads(subprocess.check_output(["git", "show", f'{frozen["commit"]}:results/heldout-{ds}-500/manifest.json'], cwd=HERE))
    ranked = sorted(manifest["selected_ids"], key=lambda q: hashlib.sha256(("stage-b-dev-v1/" + q).encode()).digest())
    if ds == "musique":
        chosen = [q for n in (2, 3, 4) for q in [x for x in ranked if int(x[0]) == n][:20]]
        records = {r["id"]: r for r in map(json.loads, raw.splitlines())}
    else:
        chosen = ranked[:60]
        papers = json.loads(raw)
        qpaper = {q["question_id"]: pid for pid, p in papers.items() for q in p["qas"]}
        train = HERE.parents[1] / "followups/ice-inputs/runs/qasper-comparison-7417094/candidates.jsonl"
        train_papers = {r["paragraph_id"].split(":")[1] for r in rows(train)}
        assert not train_papers & {qpaper[q] for q in chosen}
    assert chosen == [r["question_id"] for r in exported] == plan["selected_ids"]
    assert not set(chosen) & set(plan["train_ids"])
    members = defaultdict(set)
    subs = {}
    for r in exported:
        q = r["question_id"]
        assert len(r["context"]) == min(10, r["candidate_count"])
        assert len({p["idx"] for p in r["context"]}) == len(r["context"])
        assert r["context"] == sorted(r["context"], key=lambda p: (-p["score"], p["idx"]))
        assert r["gold_sets"] and r["references"]
        if ds == "musique":
            rec = records[q]
            assert r["question"] == rec["question"]
            assert r["gold_sets"] == [sorted(p["idx"] for p in rec["paragraphs"] if p["is_supporting"])]
            assert r["references"] == [rec["answer"], *rec["answer_aliases"]]
            pool = {p["idx"]: (p["title"], p["paragraph_text"]) for p in rec["paragraphs"]}
            subs[q] = {s["id"] for s in rec["question_decomposition"]}
            members[r["group"]].add(q)
            prefix = f"musique:dev:{q}"
        else:
            paper_id = qpaper[q]
            assert paper_id == r["group"] == r["paper_id"]
            paper = papers[paper_id]
            assert r["question"] == next(a["question"] for a in paper["qas"] if a["question_id"] == q)
            paragraphs = [(s["section_name"], t) for s in paper["full_text"] for t in s["paragraphs"] if t.strip()]
            paragraphs += [(f["file"], f["caption"]) for f in paper["figures_and_tables"] if f["caption"].strip()]
            pool = dict(enumerate(paragraphs))
            prefix = f"qasper:{paper_id}"
        assert r["candidate_count"] == len(pool)
        for p in r["context"]:
            assert p["paragraph_id"] == f'{prefix}:p{p["idx"]}' and (p["title"], p["text"]) == pool[p["idx"]]
    if ds == "musique":
        for component in members.values():
            connected = {next(iter(component))}
            while True:
                new = {q for q in chosen if any(subs[q] & subs[c] for c in connected)}
                if new == connected:
                    break
                connected |= new
            assert component == connected
    assert audit["fewer_than_ten"] == [r["question_id"] for r in exported if r["candidate_count"] < 10]
    print(ds, "verified", len(exported), "questions,", audit["groups"], "groups,", len(audit["fewer_than_ten"]), "short pools")


if __name__ == "__main__":
    for dataset in sys.argv[1:] or ["musique", "qasper"]:
        verify(dataset)
