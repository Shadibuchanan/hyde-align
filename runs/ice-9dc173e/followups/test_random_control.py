"""Run with python -m pytest runs/ice-9dc173e/followups/test_random_control.py."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

from hyde_align.retrieval import Candidate, RetrievalInput


SCRIPT = Path(__file__).with_name("random_control.py")
spec = importlib.util.spec_from_file_location("random_control", SCRIPT)
control = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = control
spec.loader.exec_module(control)


@pytest.fixture(scope="module")
def pinned():
    source = subprocess.check_output(["git", "show", "origin/milestone-pipeline:src/hyde_align/dense.py"])
    assert control.hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest() == control.PINNED_DENSE_SHA256
    module = types.ModuleType("hyde_align._pinned_control_test")
    exec(compile(source, "pinned_dense.py", "exec"), module.__dict__)
    return module


class Encoder:
    max_seq_length = 256
    metadata = {}

    def tokenize(self, text):
        ids = [int(token) for token in text.split()]
        return ids, [(i, i + 1) for i in range(len(ids))]

    def add_special_tokens(self, ids):
        return ids

    def encode_token_ids(self, sequences):
        table = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, .2], [.1, 1, 1]], dtype=np.float32)
        return np.asarray([table[ids].sum(axis=0) for ids in sequences], dtype=np.float32)


def query():
    return RetrievalInput("q", "2", tuple(Candidate(idx, f"p{idx}", str(idx % 5)) for idx in [9, 1, 11, 2, 7, 0, 8, 3, 10, 6, 5, 4]))


def original(pinned, query, passages):
    retriever = object.__new__(pinned.HydeRetriever)
    pinned.DenseRetriever.__init__(retriever, Encoder())
    retriever.passages = {query.question_id: list(passages)}
    return sorted(retriever(query), key=lambda item: (-item[1], item[0]))


def reference(result, gold):
    return {"ranking": [{"idx": idx, "score": score} for idx, score in result],
            "gold": gold, "metrics": control.metrics([idx for idx, _ in result], gold)}


@pytest.mark.parametrize("retained", [(), (0,), (0, 2), (0, 1, 2)])
def test_exact_all_subsets_and_original_reference(pinned, retained):
    q = query()
    passages = (" ".join(["0"] * 220 + ["1"]), "1", "2 4")
    gold = frozenset({1, 2, 6})
    raw = reference(original(pinned, q, passages), gold)
    filtered = reference(original(pinned, q, [passages[i] for i in retained]), gold)
    question = control.Question("q", q, passages, retained, gold, raw, filtered)
    row, checks = control.evaluate_question(question, pinned.DenseRetriever(Encoder()))
    assert all(checks[variant][field] for variant in ("raw", "filtered") for field in ("ranking_match", "metrics_match"))
    assert len(row["choices"]) == control.math.comb(3, len(retained))
    for choice in row["choices"]:
        expected = original(pinned, q, [passages[i] for i in choice["retained_indices"]])
        assert [item["idx"] for item in choice["ranking"]] == [idx for idx, _ in expected]
        assert np.allclose([item["score"] for item in choice["ranking"]], [score for _, score in expected], atol=1e-7)
        assert choice["metrics"] == control.metrics([idx for idx, _ in expected], gold)
    assert row["fallback"] == (len(retained) == 0)


def test_empty_passages_use_original_question(pinned):
    q, gold = query(), frozenset({2, 7})
    ref = reference(original(pinned, q, ["", " "]), gold)
    row, checks = control.evaluate_question(control.Question("q", q, ("", " "), (), gold, ref, ref), pinned.DenseRetriever(Encoder()))
    assert checks["raw"]["ranking_match"]
    assert checks["filtered"]["metrics_match"]
    assert row["choices"][0]["retained_indices"] == []


def test_ties_follow_original_numeric_idx():
    result = control.score_choice(np.asarray([[1, 0]], dtype=np.float32), np.asarray([[1, 0], [1, 0]], dtype=np.float32), [9, 2], (0,), None)
    assert [idx for idx, _ in result] == [2, 9]


def test_seeded_distribution_is_deterministic_and_degenerate_fallback(pinned):
    q, gold, passages = query(), frozenset({1, 2}), ("0", "1", "2")
    raw = reference(original(pinned, q, passages), gold)
    filtered = reference(original(pinned, q, []), gold)
    row, _ = control.evaluate_question(control.Question("q", q, passages, (), gold, raw, filtered), pinned.DenseRetriever(Encoder()))
    comparison = {"metrics": {key: {"raw": row["raw_metrics"][key], "filtered": row["judge_metrics"][key]} for key in row["raw_metrics"]}}
    summary, draws = control.summarize([row], comparison, 1000, 0)
    assert (summary, draws) == control.summarize([row], comparison, 1000, 0)
    assert len(draws) == 1000
    for entry in summary.values():
        assert entry["judge_minus_exact_random"] == 0
        assert entry["judge_percentile_midrank"] == 50
        assert entry["one_sided_randomization_p_ge_judge"] == 1


def test_reference_ranking_mismatch_is_reported():
    actual = [(0, .5), (1, .5)]
    saved = reference(actual[::-1], frozenset({0}))
    assert not control.check_reference(actual, saved)["ranking_match"]


@pytest.mark.parametrize("retained", [(), (0, 2)])
def test_saved_artifacts_and_decisions_are_checked(tmp_path, pinned, retained):
    q, gold, passages = query(), frozenset({1, 2}), ("0", "1", "2")
    source, judgments = tmp_path / "generation", tmp_path / "judge"
    raw, filtered = tmp_path / "raw", tmp_path / "filtered"
    for folder in (source, judgments, raw, filtered):
        folder.mkdir()
    def lines(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for folder, selected in ((source, passages), (judgments, [passages[i] for i in retained])):
        lines(folder / "hyde.jsonl", [{"question_id": "q", "question": q.question, "passages": selected}])
    decisions = [{"question_id": "q", "passage_index": i, "decision": "kept" if i in retained else "dropped"} for i in range(3)]
    lines(judgments / "decisions.jsonl", decisions)
    for folder, selected in ((raw, passages), (filtered, [passages[i] for i in retained])):
        expected = original(pinned, q, selected)
        control.write_json(folder / "summary.json", {"status": "complete", "evaluation_ids": ["q"]})
        control.write_json(folder / "manifest.json", {"selected_ids": ["q"]})
        control.write_json(folder / "failures.json", [])
        lines(folder / "rankings.jsonl", [{"question_id": "q", "method": "hyde", "ranking": reference(expected, gold)["ranking"]}])
        lines(folder / "per_question.jsonl", [{"question_id": "q", "method": "hyde", "gold_support_idxs": list(gold), "metrics": control.metrics([idx for idx, _ in expected], gold)}])
    lines(raw / "candidates.jsonl", [{"question_id": "q", "idx": c.idx, "paragraph_id": c.paragraph_id,
          "text": c.text, "text_sha256": control.hashlib.sha256(c.text.encode()).hexdigest()} for c in q.candidates])
    comparison = {"raw_run": str(raw), "filtered_run": str(filtered), "questions": 1,
                  "decisions": dict(control.Counter(d["decision"] for d in decisions)), "fallback": int(not retained)}
    loaded = control.load_questions(source, judgments, comparison, expected_count=1)
    assert loaded[0].retained == retained
    assert loaded[0].gold == gold
    lines(judgments / "decisions.jsonl", decisions[1:])
    comparison["decisions"] = dict(control.Counter(d["decision"] for d in decisions[1:]))
    with pytest.raises(ValueError, match="missing passage decision"):
        control.load_questions(source, judgments, comparison, expected_count=1)
