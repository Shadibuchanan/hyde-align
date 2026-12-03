"""Apply the verified development CPU retriever to the confirmation IDs."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "validation"


def main(dataset):
    assert dataset in {"musique", "qasper"}
    frozen = json.loads((HERE / "frozen.json").read_bytes())[dataset]
    previous_plan = json.loads((PREVIOUS / "frozen.json").read_bytes())[dataset]
    assert len(frozen["selected_ids"]) == len(set(frozen["selected_ids"])) == 60
    assert set(frozen["selected_ids"]).isdisjoint(previous_plan["selected_ids"])
    source_name = frozen["source"]["filename"]
    local_link = HERE / source_name
    upstream = (PREVIOUS / source_name).resolve()
    if not local_link.exists():
        local_link.symlink_to(upstream)
    assert local_link.resolve() == upstream
    script = PREVIOUS / "prepare.py"
    assert hashlib.sha256(script.read_bytes()).hexdigest() == "ce373d3dab77fbc81e855ca62dcc82ec58f751fad83d5112421abb2cb7e3f346"
    import importlib.util
    spec = importlib.util.spec_from_file_location("validation_prepare", script)
    retriever = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(retriever)
    retriever.HERE = HERE
    retriever.main(dataset)
    output = HERE / f"{dataset}.jsonl"
    rows = [json.loads(line) for line in output.read_text(encoding="utf8").splitlines()]
    assert [r["question_id"] for r in rows] == frozen["selected_ids"]
    excluded = set(frozen["excluded_units"])
    for row in rows:
        units = [row["paper_id"]] if dataset == "qasper" else row["subquestion_ids"]
        assert excluded.isdisjoint(units)
    audit_file = HERE / f"{dataset}-audit.json"
    audit = json.loads(audit_file.read_bytes())
    assert audit["sha256_output"] == hashlib.sha256(output.read_bytes()).hexdigest()
    audit.update(previous_development_id_overlap=0, prior_train_or_dev_unit_overlap=0)
    audit_file.write_text(json.dumps(audit, indent=2), encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1])
