"""Replay an exact-object wrapper repair on the archived dense reader outputs."""
import json
import re
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean

from jsonschema import Draft202012Validator

OUT = Path(__file__).resolve().parent
RUN = OUT.parent.parent
base = runpy.run_path(str(RUN / "followups" / "answer_control.py"))
scorer, digest = base["canonical"](RUN)
validator = Draft202012Validator(scorer["SCHEMA"])
decoder = json.JSONDecoder()


def unwrap(raw):
    """Extract a single schema-valid object surrounded only by prose or fences."""
    start = raw.find("{")
    if start < 0:
        return None
    try:
        obj, end = decoder.raw_decode(raw, start)
    except ValueError:
        return None
    wrapper = raw[:start] + raw[end:]
    if re.search(r'[{}\[\]"]', wrapper) or not validator.is_valid(obj):
        return None
    return obj


example = {"answer": "Example", "citations": ["P1"], "insufficient": False}
encoded = json.dumps(example)
assert unwrap("Here is the object.\n```json\n" + encoded + "\n```") == example
assert unwrap(encoded + "\nContext follows.") == example
for invalid in (encoded + encoded, encoded[:-1], '{"wrapper":' + encoded,
                '{"answer":"example"}', "[" + encoded + "]", "", '{"answer": "'):
    assert unwrap(invalid) is None

report = {"scorer_sha256": digest, "new_model_calls": 0, "datasets": {}}
events = []
comparisons = []
for dataset in ("musique", "qasper"):
    folder = OUT / "archive" / (dataset + "-answers")
    config = json.loads((folder / "answer_config.json").read_text())
    assert config["schema"] == scorer["SCHEMA"]
    dense = base["indexed"](base["read"](folder / "dense.jsonl"))
    hyde = base["indexed"](base["read"](folder / "hyde.jsonl"))
    original = base["indexed"]([r for r in base["read"](OUT / "per_question.jsonl") if r["dataset"] == dataset])
    assert dense.keys() == hyde.keys() == original.keys() and len(dense) == 100
    repairs = 0
    reasons = Counter()
    rows = []
    for qid, row in dense.items():
        raw = row["raw_output"]
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as err:
            obj = unwrap(raw)
            repairs += obj is not None
            category = "other_malformed_output"
            if obj is not None:
                category = "wrapped_complete_object"
            elif not raw.strip():
                category = "empty_output"
            elif row["finish_reason"] == "length":
                category = "length_limit_in_answer" if err.msg.startswith("Unterminated string") else "length_limit_other"
                if '"citations": [' in raw and '"insufficient"' not in raw and raw.rstrip().endswith(","):
                    category = "length_limit_in_citation_array"
            elif err.msg.startswith("Unterminated string") and raw.rstrip().endswith(("\u201d}", "\u201d")):
                category = "stopped_with_unterminated_answer_and_typographic_quote"
            reasons[category] += 1
            events.append({
                "dataset": dataset, "question_id": qid, "category": category, "raw_output": raw,
                "finish_reason": row["finish_reason"], "completion_tokens": row["completion_tokens"],
                "decoder_error": err.msg, "error_offset": err.pos, "recovered_complete_object": obj is not None,
                "literal_missing_field_names": [k for k in config["schema"]["required"] if json.dumps(k) not in raw],
            })
        if obj is not None:
            validator.validate(obj)
        routes = {}
        insufficient = obj is None or obj["insufficient"]
        prediction = "" if insufficient else obj["answer"]
        routes["dense_repaired"] = (prediction, insufficient, "dense")
        if insufficient and not hyde[qid]["insufficient"]:
            routes["repair_then_hyde"] = (hyde[qid]["prediction"], False, "hyde")
        else:
            routes["repair_then_hyde"] = routes["dense_repaired"]
        entry = {"dataset": dataset, "question_id": qid, "retry_after_repair": insufficient}
        for method, (pred, abstained, selected) in routes.items():
            refs = row["references"]
            entry[method] = {
                "f1": max(scorer["token_f1"](pred, ref) for ref in refs),
                "exact_match": float(any(scorer["normalize"](pred) == scorer["normalize"](ref) for ref in refs)),
                "abstained": abstained,
                "selected": selected,
            }
        entry["original_dense"] = original[qid]["dense"]
        entry["original_fallback"] = original[qid]["fallback"]
        rows.append(entry)
    compared = {}
    for method in ("original_dense", "dense_repaired", "original_fallback", "repair_then_hyde"):
        compared[method] = {
            "f1": mean(r[method]["f1"] for r in rows),
            "exact_match": mean(r[method]["exact_match"] for r in rows),
            "abstentions": sum(r[method]["abstained"] for r in rows),
        }
    report["datasets"][dataset] = {
        "questions": len(rows), "invalid_dense_json": sum(reasons.values()), "classes": dict(reasons),
        "repaired_complete_objects": repairs, "scores": compared,
        "hyde_attempts_after_repair": sum(r["retry_after_repair"] for r in rows),
        "changed_hyde_attempts": sum(r["retry_after_repair"] != original[r["question_id"]]["attempted_fallback"] for r in rows),
        "changed_final_source": sum(r["repair_then_hyde"]["selected"] != original[r["question_id"]]["selected"] for r in rows),
    }
    comparisons.extend(rows)

(OUT / "format_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
for path, output in (("format_invalid_rows.jsonl", events), ("format_comparison.jsonl", comparisons)):
    (OUT / path).write_text("".join(json.dumps(r) + "\n" for r in output), encoding="utf8")
