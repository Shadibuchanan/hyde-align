"""Dataset preparation, separate from inference inputs."""

import json
import hashlib
from pathlib import Path
import random
from collections import Counter

from .retrieval import Candidate, RetrievalInput


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def source_identity(path, provenance=None):
    if Path(path).name != "musique_ans_v1.0_train.jsonl":
        raise ValueError("input must retain the native training-release filename musique_ans_v1.0_train.jsonl")
    with Path(path).open("rb") as source:
        sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("provenance must be a JSON object")
    if provenance and provenance.get("sha256", sha256) != sha256:
        raise ValueError("declared provenance SHA-256 does not match input bytes")
    return {"release": "MuSiQue-Ans v1.0", "split": "train", "filename": Path(path).name,
            "sha256": sha256,
            "provenance": provenance or {"source": "user-supplied local file; verify official release origin"}}


def freeze_manifest(records, source, seed, strata):
    selected = sample(records, seed, strata)
    return {"protocol": "musique-ans-v1.0-supplied-context-v1", "source": source, "seed": seed,
            "strata": {str(hop): count for hop, count in sorted(strata.items())},
            "selected_ids": [row["id"] for row in selected],
            "selected_content_sha256": {row["id"]: digest(row) for row in selected}}


def validate_manifest(manifest, records, source):
    if manifest["source"]["sha256"] != source["sha256"]:
        raise ValueError("manifest source hash mismatch")
    if manifest["source"]["release"] != "MuSiQue-Ans v1.0" or manifest["source"]["split"] != "train":
        raise ValueError("manifest must identify MuSiQue-Ans v1.0 train")
    ids = manifest["selected_ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("manifest contains empty or duplicate selected IDs")
    by_id = {row["id"]: row for row in records}
    for question_id in ids:
        if question_id not in by_id:
            raise ValueError(f"manifest question not eligible: {question_id}")
        if manifest["selected_content_sha256"].get(question_id) != digest(by_id[question_id]):
            raise ValueError(f"manifest content hash mismatch: {question_id}")
    actual = dict(Counter(str(len(by_id[question_id]["question_decomposition"])) for question_id in ids))
    if actual != manifest["strata"]:
        raise ValueError("manifest stratum counts mismatch")
    expected = [row["id"] for row in sample(records, manifest["seed"], {int(h): n for h, n in manifest["strata"].items()})]
    if ids != expected:
        raise ValueError("manifest selected IDs/order do not match declared sampling seed")


def load_records(path):
    records, exclusions = [], []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("record must be an object")
                records.append((line_number, record))
            except (json.JSONDecodeError, ValueError) as error:
                exclusions.append({"line": line_number, "reason": "malformed_json", "detail": str(error)})
    ids = Counter(row.get("id") for _, row in records if isinstance(row.get("id"), str))
    eligible, candidate_counts = [], Counter()
    for line_number, row in records:
        paragraphs = row.get("paragraphs")
        if isinstance(paragraphs, list):
            candidate_counts[str(len(paragraphs))] += 1
        reason = eligibility_error(row, ids)
        if reason:
            exclusions.append({"line": line_number, "question_id": row.get("id"), "reason": reason})
        else:
            eligible.append(row)
    return eligible, {"eligibility_version": 1, "input_records": len(records) + sum(e["reason"] == "malformed_json" for e in exclusions),
                      "eligible_count": len(eligible), "excluded_count": len(exclusions),
                      "exclusions": exclusions, "candidate_counts": dict(candidate_counts),
                      "eligible_hop_counts": dict(Counter(str(len(row["question_decomposition"])) for row in eligible))}


def eligibility_error(row, ids):
    question_id = row.get("id")
    if not isinstance(question_id, str) or not question_id.strip():
        return "invalid_question_id"
    if ids[question_id] != 1:
        return "duplicate_question_id"
    if row.get("answerable") is not True:
        return "unanswerable"
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        return "unusable_question"
    paragraphs = row.get("paragraphs")
    if not isinstance(paragraphs, list) or len(paragraphs) != 20:
        return "candidate_count"
    if any(not isinstance(p, dict) or type(p.get("idx")) is not int or p["idx"] < 0 for p in paragraphs):
        return "invalid_paragraph_idx"
    if len({p["idx"] for p in paragraphs}) != len(paragraphs):
        return "duplicate_paragraph_idx"
    if any(not isinstance(p.get("paragraph_text"), str) or not p["paragraph_text"].strip() for p in paragraphs):
        return "unusable_text"
    if any(type(p.get("is_supporting")) is not bool for p in paragraphs):
        return "invalid_support_label"
    gold = {p["idx"] for p in paragraphs if p["is_supporting"]}
    if not gold:
        return "missing_supports"
    decomposition = row.get("question_decomposition")
    if not isinstance(decomposition, list) or len(decomposition) not in (2, 3, 4):
        return "invalid_hop"
    if not question_id.startswith(f"{len(decomposition)}hop"):
        return "hop_id_mismatch"
    if any(not isinstance(step, dict) or type(step.get("paragraph_support_idx")) is not int
           or step["paragraph_support_idx"] not in gold for step in decomposition):
        return "broken_support_mapping"
    if {step["paragraph_support_idx"] for step in decomposition} != gold:
        return "broken_support_mapping"
    return None


def sample(records, seed, strata):
    if not strata or any(type(hop) is not int or hop not in (2, 3, 4) or type(count) is not int or count <= 0
                         for hop, count in strata.items()):
        raise ValueError("strata must request positive integer counts for hops 2, 3, or 4")
    rng = random.Random(seed)
    selected = []
    for hop, count in sorted(strata.items()):
        pool = sorted((row for row in records if len(row["question_decomposition"]) == hop), key=lambda row: row["id"])
        if len(pool) < count:
            raise ValueError(f"stratum shortfall {hop}-hop: requested {count}, available {len(pool)}")
        selected.extend(rng.sample(pool, count))
    return selected


def inference_view(row):
    return RetrievalInput(row["id"], row["question"], tuple(
        Candidate(p["idx"], f"musique:train:{row['id']}:p{p['idx']}", p["paragraph_text"])
        for p in sorted(row["paragraphs"], key=lambda p: p["idx"])
    ))
