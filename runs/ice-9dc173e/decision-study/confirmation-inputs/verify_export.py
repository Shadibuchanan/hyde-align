"""Read back the exported raw records on ICE, or verify the resulting local copy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from freeze import HERE, PREVIOUS, TRAIN_MANIFESTS, draw, file_hash, manifest, metadata


def verify(dataset, transfer_only):
    frozen_file = HERE / "frozen.json"
    plan = json.loads(frozen_file.read_bytes())[dataset]
    output = HERE / f"{dataset}.jsonl"
    audit_file = HERE / f"{dataset}-audit.json"
    proof_file = HERE / f"{dataset}-verification.json"
    audit = json.loads(audit_file.read_bytes())
    rows = [json.loads(line) for line in output.read_text(encoding="utf8").splitlines()]
    assert audit["sha256_output"] == file_hash(output)
    assert [r["question_id"] for r in rows] == plan["selected_ids"] and len(set(plan["selected_ids"])) == 60
    excluded = set(plan["excluded_units"])
    for r in rows:
        units = [r["paper_id"]] if dataset == "qasper" else r["subquestion_ids"]
        assert excluded.isdisjoint(units)
        ctx = r["context"]
        assert len({p["idx"] for p in ctx}) == len(ctx) == min(10, r["candidate_count"])
        assert all(math.isfinite(p["score"]) for p in ctx)
        assert ctx == sorted(ctx, key=lambda p: (-p["score"], p["idx"]))
    receipt = dict(question_count=len(rows), source_sha256=plan["source"]["sha256"], export_sha256=file_hash(output),
                   audit_sha256=file_hash(audit_file), frozen_sha256=file_hash(frozen_file))
    if transfer_only:
        assert json.loads(proof_file.read_bytes()) == receipt
        print(dataset, "verified transferred export and source receipt")
        return

    from hyde_align import data, qasper
    ds_module = qasper if dataset == "qasper" else data
    source = PREVIOUS / plan["source"]["filename"]
    assert file_hash(source) == receipt["source_sha256"]
    first = json.loads((PREVIOUS / "frozen.json").read_bytes())[dataset]
    dev = manifest(f"heldout-{dataset}-500", first["manifest_sha256"])
    train = manifest(*TRAIN_MANIFESTS[dataset])
    train_source = Path("data") / train["source"]["filename"]
    assert file_hash(train_source) == train["source"]["sha256"]
    train_meta = metadata(train_source, set(train["selected_ids"]), dataset)
    dev_meta = metadata(source, set(dev["selected_ids"]), dataset)
    prior_units = set().union(*train_meta.values(), *(dev_meta[q] for q in first["selected_ids"]))
    prior_ids = set(train_meta) | set(first["selected_ids"])
    assert prior_units == excluded
    expected, counts = draw(dev_meta, prior_ids, prior_units, dataset)
    assert expected == plan["selected_ids"]
    saved_counts = json.loads((HERE / "eligibility.json").read_bytes())[dataset]
    assert all(saved_counts[k] == v for k, v in counts.items())
    originals = {r["id"]: r for r in ds_module.load_records(source)[0]}
    for row in rows:
        q = row["question_id"]
        raw = originals[q]
        assert data.digest(raw) == plan["content_hashes"][q] == dev["selected_content_sha256"][q]
        assert row["question"] == raw["question"] and row["candidate_count"] == len(raw["paragraphs"])
        if dataset == "musique":
            refs = [raw["answer"], *raw["answer_aliases"]]
            gold = [sorted(p["idx"] for p in raw["paragraphs"] if p["is_supporting"])]
            assert row["subquestion_ids"] == [s["id"] for s in raw["question_decomposition"]]
            connected = {q}
            while True:
                union = set().union(*(dev_meta[item] for item in connected))
                neighbors = {item for item in expected if not union.isdisjoint(dev_meta[item])}
                if neighbors == connected:
                    break
                connected = neighbors
            assert row["group"] == min(connected) and row["hop"] == len(raw["question_decomposition"])
            prefix = f"musique:dev:{q}"
        else:
            refs, gold = raw["answers"], raw["gold_sets"]
            assert row["group"] == row["paper_id"] == raw["paper_id"] and row["answer_type"] == raw["answer_type"]
            prefix = "qasper:" + raw["paper_id"]
        assert row["references"] == refs and row["gold_sets"] == gold
        paragraphs = {p["idx"]: p for p in raw["paragraphs"]}
        for p in row["context"]:
            origin = paragraphs[p["idx"]]
            assert (p["text"], p["title"]) == (origin["paragraph_text"], origin["title"])
            assert p["paragraph_id"] == f'{prefix}:p{p["idx"]}'
    proof_file.write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(dataset, "verified raw source, selection, all annotations, contexts, and groups")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["musique", "qasper"])
    cli.add_argument("--transfer-only", action="store_true")
    options = cli.parse_args()
    verify(options.dataset, options.transfer_only)
