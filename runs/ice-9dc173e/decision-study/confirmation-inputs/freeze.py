"""Freeze confirmation IDs and check exclusions. Run from the project root on ICE."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "validation"
SALT = "stage-b-confirmation-v1/"
TRAIN_MANIFESTS = {
    "musique": ("milestone-100", "cae0b044887d3c8d3f17e04a285f915e0f4c3c372151a0b2bd282a7c9a97a0e1"),
    "qasper": ("qasper-100", "7616366ac9a766c1bab1ab1c4a4d958e8e8465e7878536bcfbcff7a74895548f"),
}


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(name, expected):
    payload = (Path("results") / name / "manifest.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        payload = payload.replace(b"\r\n", b"\n")
    assert hashlib.sha256(payload).hexdigest() == expected
    return json.loads(payload)


def metadata(path, wanted, dataset):
    """Read only question identity and exclusion-group membership from source records."""
    info = {}
    if dataset == "qasper":
        for paper, entry in json.loads(path.read_bytes()).items():
            for item in entry["qas"]:
                q = item["question_id"]
                if q in wanted:
                    assert q not in info
                    info[q] = frozenset([paper])
    else:
        with path.open(encoding="utf8") as handle:
            for line in handle:
                record = json.loads(line)
                q = record["id"]
                if q in wanted:
                    assert q not in info
                    units = [item["id"] for item in record["question_decomposition"]]
                    assert len(units) == int(q[0]) and units
                    info[q] = frozenset(units)
    assert set(info) == wanted
    return info


def draw(dev_info, seen_ids, seen_units, dataset):
    unique = [q for q in dev_info if q not in seen_ids]
    eligible = sorted((q for q in unique if dev_info[q].isdisjoint(seen_units)),
                      key=lambda q: (hashlib.sha256((SALT + q).encode()).digest(), q))
    strata = [(f"{h}hop", 20) for h in (2, 3, 4)] if dataset == "musique" else [("", 60)]
    selected, counts = [], {}
    for prefix, quota in strata:
        in_stratum = [q for q in eligible if q.startswith(prefix)]
        counts[prefix or "all"] = {"eligible": len(in_stratum), "required": quota, "shortfall": max(0, quota - len(in_stratum))}
        selected.extend(in_stratum[:quota])
    return selected, {"manifest_ids": len(dev_info), "excluded_prior_ids": len(dev_info) - len(unique),
                      "excluded_shared_groups_after_id_exclusion": len(unique) - len(eligible), "strata": counts}


def main():
    assert file_hash(PREVIOUS / "frozen.json") == "cfad72fd83f31fe79543bbd1ead93c56f78114aa92cdcc1e6eaabd9d485e8cbe"
    previous = json.loads((PREVIOUS / "frozen.json").read_bytes())
    assert previous["commit"] == "9dc173e6c73febdfb0e7d18483685bfad68041a2"
    plan = {"commit": previous["commit"], "salt": SALT, "sha256_source_code": previous["sha256_source_code"]}
    counts = {}
    for ds, (train_dir, train_hash) in TRAIN_MANIFESTS.items():
        prior = previous[ds]
        dev = manifest(f"heldout-{ds}-500", prior["manifest_sha256"])
        train = manifest(train_dir, train_hash)
        train_ids, prior_ids, dev_ids = map(set, (train["selected_ids"], prior["selected_ids"], dev["selected_ids"]))
        assert len(train_ids) == 100 and len(prior_ids) == 60 and len(dev_ids) == 500 and prior_ids <= dev_ids
        train_file = Path("data") / train["source"]["filename"]
        dev_file = PREVIOUS / dev["source"]["filename"]
        assert file_hash(train_file) == train["source"]["sha256"] and file_hash(dev_file) == dev["source"]["sha256"]
        train_info = metadata(train_file, train_ids, ds)
        dev_info = metadata(dev_file, dev_ids, ds)
        seen_units = set().union(*train_info.values(), *(dev_info[q] for q in prior_ids))
        chosen, counts[ds] = draw(dev_info, prior_ids | train_ids, seen_units, ds)
        assert set(chosen).isdisjoint(prior_ids | train_ids)
        assert all(dev_info[q].isdisjoint(seen_units) for q in chosen)
        counts[ds].update(previous_training_ids=100, previous_development_ids=60, previous_units=len(seen_units),
                          source_sha256=dev["source"]["sha256"], group_overlap=0, question_overlap=0)
        plan[ds] = {"selected_ids": chosen, "train_ids": sorted(train_ids), "source": dev["source"],
                    "manifest_sha256": prior["manifest_sha256"], "excluded_units": sorted(seen_units),
                    "content_hashes": {q: dev["selected_content_sha256"][q] for q in chosen}}
    (HERE / "eligibility.json").write_text(json.dumps(counts, indent=2), encoding="utf8")
    if any(s["shortfall"] for ds in counts.values() for s in ds["strata"].values()):
        raise SystemExit("Disjoint quota shortfall. See eligibility.json. Confirmation inputs were not released.")
    frozen = HERE / "frozen.json"
    payload = json.dumps(plan, indent=2)
    if frozen.exists():
        assert frozen.read_text(encoding="utf8") == payload, "Earlier freeze differs."
    else:
        frozen.write_text(payload, encoding="utf8")
    print("Frozen confirmation IDs and verified group separation for both datasets.")


if __name__ == "__main__":
    main()
