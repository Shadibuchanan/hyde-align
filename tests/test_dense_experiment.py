"""Dense behavior observed only through the public experiment runner."""

import json
import math
import re
from collections import Counter

import pytest

from hyde_align import run_experiment
from test_experiment import question


class ControlledEncoder:
    """External token encoder fixture; token IDs deliberately cannot round-trip as text."""

    max_seq_length = 256
    metadata = {"implementation": "controlled fixture", "device": "cpu", "dtype": "float32"}

    def tokenize(self, text):
        words = list(re.finditer(r"\S+", text))
        return ([{"query": 10, "relevant": 11, "neutral": 12, "opposite": 13}.get(m.group(), 12)
                 for m in words], [(m.start(), m.end()) for m in words])

    def add_special_tokens(self, ids):
        return [101, *ids, 102]

    def encode_token_ids(self, sequences):
        vectors = {10: [1.0, 0.0], 11: [8.0, 0.0], 12: [0.0, 2.0], 13: [-1.0, 0.0]}
        return [vectors[ids[1]] for ids in sequences]


def run_dense(tmp_path, records=None, encoder=None, **options):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in (records or [question()])), encoding="utf-8")
    strata = dict(Counter(len(row["question_decomposition"]) for row in (records or [question()])))
    return run_experiment(source, tmp_path / "run", strata=strata,
                          methods=("bm25", "dense"), dense_encoder=encoder or ControlledEncoder(), **options)


def test_both_methods_share_inputs_and_dense_normalizes_scores_with_numeric_ties(tmp_path):
    record = question()
    record["question"] = "query"
    for paragraph in record["paragraphs"]:
        paragraph["paragraph_text"] = "relevant" if paragraph["idx"] == 7 else "neutral"
    result = run_dense(tmp_path, [record])
    assert result["status"] == "complete"
    sparse, dense = result["rankings"]
    assert sparse["input_sha256"] == dense["input_sha256"]
    assert {p["paragraph_id"] for p in sparse["ranking"]} == {p["paragraph_id"] for p in dense["ranking"]}
    assert [p["idx"] for p in dense["ranking"]] == [7, 0, 1, 2, 3, 4, 5, 6, *range(8, 20)]
    assert dense["ranking"][0]["score"] == pytest.approx(1.0)
    assert dense["ranking"][1]["score"] == 0.0
    assert result["summary"]["methods"]["dense"] == {
        "count": 1, "recall@5": 1.0, "recall@10": 1.0,
        "complete_support@5": 1.0, "complete_support@10": 1.0,
        "ndcg@5": 1.0, "ndcg@10": 1.0,
    }


def test_long_paragraph_keeps_exact_token_coverage_and_equal_normalized_window_weight(tmp_path):
    record = question()
    record["question"] = "query"
    long_text = "relevant " * 220 + "neutral"
    record["paragraphs"][19]["paragraph_text"] = long_text
    result = run_dense(tmp_path, [record])
    assert result["status"] == "complete"
    dense = result["rankings"][1]["ranking"]
    assert len(dense) == 20
    assert dense[0]["idx"] == 0
    # Orthogonal unit windows averaged equally, irrespective of token count or raw norm.
    assert dense[0]["score"] == pytest.approx(0.70710678)
    windows = [json.loads(line) for line in (tmp_path / "run" / "dense_windows.jsonl").read_text().splitlines()]
    paragraph = [w for w in windows if w["paragraph_id"] == "musique:train:2hop_fixture:p0"]
    assert [(w["token_start"], w["token_end"], w["encoded_length"]) for w in paragraph] == [(0, 220, 222), (220, 221, 3)]
    assert [token for w in paragraph for token in w["content_token_ids"]] == [11] * 220 + [12]
    assert paragraph[0]["source_offsets"][0] == [0, 8]
    assert paragraph[1]["source_offsets"] == [[1980, 1987]]
    assert all(w["encoded_length"] <= 256 for w in windows)


@pytest.mark.parametrize("problem,reason", [
    ("long_query", "query exceeds encoder limit"),
    ("short_encoder", "window exceeds encoder limit"),
    ("zero_vector", "zero-norm window"),
    ("cancelled_centroid", "zero-norm paragraph"),
    ("empty_vectors", "invalid encoder output"),
    ("nonfinite_vector", "nonfinite encoder output"),
    ("tokenless", "no content tokens"),
])
def test_dense_failures_are_explicit_keep_denominator_and_block_results_table(tmp_path, problem, reason):
    record = question()
    record["question"] = "query"
    encoder = ControlledEncoder()
    if problem == "long_query":
        record["question"] = "query " * 255
    elif problem == "short_encoder":
        encoder.max_seq_length = 221
        record["paragraphs"][0]["paragraph_text"] = "neutral " * 220
    elif problem == "zero_vector":
        encoder.encode_token_ids = lambda sequences: [[0.0, 0.0] for _ in sequences]
    elif problem == "cancelled_centroid":
        record["paragraphs"][0]["paragraph_text"] = "relevant " * 220 + "opposite"
    elif problem == "empty_vectors":
        encoder.encode_token_ids = lambda sequences: []
    elif problem == "nonfinite_vector":
        encoder.encode_token_ids = lambda sequences: [[float("nan"), 0.0] for _ in sequences]
    elif problem == "tokenless":
        encoder.tokenize = lambda text: ([], [])
    result = run_dense(tmp_path, [record], encoder=encoder)
    assert result["status"] == "incomplete"
    assert reason in result["failures"][0]["reason"]
    assert result["failures"][0]["method"] == "dense"
    assert result["summary"]["methods"]["dense"] == {
        "count": 1, "recall@5": 0.0, "recall@10": 0.0,
        "complete_support@5": 0.0, "complete_support@10": 0.0,
        "ndcg@5": 0.0, "ndcg@10": 0.0,
    }
    assert "INCOMPLETE" in (tmp_path / "run" / "results.md").read_text()


def test_frozen_replay_reuses_embeddings_without_changing_configuration_identity(tmp_path):
    record = question()
    record["question"] = "query"
    first = run_dense(tmp_path / "first", [record], embedding_cache=tmp_path / "cache")
    replay = run_dense(tmp_path / "replay", [record], embedding_cache=tmp_path / "cache",
                       manifest_path=tmp_path / "first" / "run" / "manifest.json")
    assert first["status"] == replay["status"] == "complete"
    assert first["rankings"] == replay["rankings"]
    assert first["summary"]["config_sha256"] == replay["summary"]["config_sha256"]
    runtime = replay["metadata"]["methods"]["dense"]["runtime"]
    assert runtime["encoded_windows"] == 0
    assert runtime["cache_hits"] == 21
    assert runtime["timings_seconds"]["encoding"] == 0.0
    revised = run_dense(tmp_path / "revision", [record], embedding_cache=tmp_path / "cache", model_revision="b" * 40)
    assert revised["metadata"]["methods"]["dense"]["runtime"]["encoded_windows"] > 0
    assert revised["summary"]["config_sha256"] != first["summary"]["config_sha256"]
    changed = question()
    changed["question"] = "query"
    changed["paragraphs"][0]["paragraph_text"] = "relevant"
    updated = run_dense(tmp_path / "updated", [changed], embedding_cache=tmp_path / "cache")
    assert updated["metadata"]["methods"]["dense"]["runtime"]["encoded_windows"] == 1
    assert updated["rankings"][1]["ranking"][0]["idx"] == 19


def test_dense_scope_and_gold_isolation_preserve_shared_metrics(tmp_path):
    first = question("3hop_first", supports=(0, 4, 7), hop=3)
    first["question"] = "query"
    second = question("2hop_second")
    second["question"] = "query"
    second["paragraphs"][0]["paragraph_text"] = "relevant"
    before = run_dense(tmp_path / "before", [first, second])
    dense = {row["question_id"]: row for row in before["rankings"] if row["method"] == "dense"}
    assert dense["3hop_first"]["ranking"][0]["idx"] == 0
    assert dense["2hop_second"]["ranking"][0]["idx"] == 19
    scores = next(row for row in before["per_question"] if row["method"] == "dense" and row["question_id"] == "3hop_first")
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert scores["metrics"] == {"recall@5": pytest.approx(2 / 3), "recall@10": 1.0,
                                 "complete_support@5": 0.0, "complete_support@10": 1.0,
                                 "ndcg@5": pytest.approx((1 + 1 / math.log2(6)) / ideal),
                                 "ndcg@10": pytest.approx((1 + 1 / math.log2(6) + 1 / math.log2(9)) / ideal)}
    changed = question("3hop_first", supports=(10, 11), hop=3)
    changed["question"] = "query"
    changed["answer"] = "query relevant secret"
    changed["answer_aliases"] = ["query"]
    for paragraph in changed["paragraphs"]:
        paragraph["title"] = "query relevant"
    for step in changed["question_decomposition"]:
        step["answer"] = "query"
    after = run_dense(tmp_path / "after", [changed, second])
    for original, revised in zip(before["rankings"], after["rankings"]):
        assert original["ranking"] == revised["ranking"]
        assert original["input_sha256"] == revised["input_sha256"]
    for row in after["rankings"]:
        assert all(f":{row['question_id']}:" in p["paragraph_id"] for p in row["ranking"])


def test_dense_requires_pinned_revision_and_records_preparation_failure(tmp_path):
    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    source.write_text(json.dumps(question()) + "\n")
    result = run_experiment(source, tmp_path / "run", strata={2: 1}, methods="bm25,dense", model_revision="main")
    assert result["status"] == "incomplete"
    assert "pinned 40-character commit SHA" in result["failures"][0]["reason"]
