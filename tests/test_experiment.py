import json
import math
import re

import pytest

from hyde_align import run_experiment


def question(question_id="2hop_fixture", supports=(0, 7), hop=2):
    return {
        "id": question_id,
        "question": "unmatched",
        "answerable": True,
        "answer": "secret answer",
        "answer_aliases": ["hidden alias"],
        "question_decomposition": [
            {"paragraph_support_idx": supports[i % len(supports)], "answer": "hidden"}
            for i in range(hop)
        ],
        "paragraphs": [
            {"idx": i, "title": "unmatched", "paragraph_text": "neutral candidate",
             "is_supporting": i in supports}
            for i in reversed(range(20))
        ],
    }


def run_fixture(tmp_path, records=None, **options):
    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in (records or [question()])), encoding="utf-8")
    return run_experiment(source, tmp_path / "run", strata={2: 1}, **options)


def test_bm25_ranks_complete_candidate_pool_with_numeric_ties_and_measured_support(tmp_path):
    result = run_fixture(tmp_path)
    assert result["status"] == "complete"
    assert [item["idx"] for item in result["rankings"][0]["ranking"]] == list(range(20))
    assert result["per_question"][0]["metrics"] == {
        "recall@5": 0.5, "recall@10": 1.0,
        "complete_support@5": 0.0, "complete_support@10": 1.0,
        "ndcg@5": pytest.approx(1 / (1 + 1 / math.log2(3))),
        "ndcg@10": pytest.approx((1 + 1 / math.log2(9)) / (1 + 1 / math.log2(3))),
    }
    assert result["summary"]["methods"]["bm25"]["count"] == 1
    saved = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert saved == result["summary"]


def test_bm25_scores_match_rank_bm25():
    from rank_bm25 import BM25Okapi
    from hyde_align.retrieval import Candidate, RetrievalInput, bm25

    texts = ["the cat sat on the mat", "the dog sat on the log", "the cat and the dog", "a bird", ""]
    query = RetrievalInput("q", "The cat sat, sat with the dog?", tuple(Candidate(i, f"p{i}", text) for i, text in enumerate(texts)))
    tokenize = lambda text: re.findall(r"[^\W_]+", text.lower())
    expected = BM25Okapi([tokenize(text) for text in texts], k1=1.5, b=0.75, epsilon=0.25).get_scores(tokenize(query.question))
    scores = dict(bm25(query))
    assert [scores[i] for i in range(len(texts))] == [float(score) for score in expected]


def test_freezes_balanced_manifest_before_selecting_named_smoke_subset(tmp_path):
    records = [question(f"{hop}hop_{i:03}", hop=hop) for hop in (2, 3, 4) for i in range(35)]
    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in reversed(records)), encoding="utf-8")
    result = run_experiment(source, tmp_path / "smoke", smoke_size=3)
    manifest = result["manifest"]
    assert manifest["seed"] == 42
    assert manifest["strata"] == {"2": 34, "3": 33, "4": 33}
    assert len(set(manifest["selected_ids"])) == 100
    assert result["summary"]["evaluation_ids"] == manifest["selected_ids"][:3]
    assert result["summary"]["subset_name"] == "frozen-prefix-3-smoke"
    repeated = run_experiment(source, tmp_path / "repeated", manifest_path=tmp_path / "smoke" / "manifest.json", smoke_size=3)
    assert repeated["manifest"] == manifest
    assert repeated["rankings"] == result["rankings"]


@pytest.mark.parametrize("problem", ["duplicate_question_id", "candidate_count", "duplicate_paragraph_idx", "missing_supports", "unusable_text", "broken_support_mapping", "unanswerable"])
def test_audits_ineligible_records_before_sampling(tmp_path, problem):
    bad = question("2hop_bad")
    records = [question(), bad]
    if problem == "duplicate_question_id":
        records.append(question("2hop_bad"))
    elif problem == "candidate_count":
        bad["paragraphs"].pop()
    elif problem == "duplicate_paragraph_idx":
        bad["paragraphs"][0]["idx"] = bad["paragraphs"][1]["idx"]
    elif problem == "missing_supports":
        for paragraph in bad["paragraphs"]:
            paragraph["is_supporting"] = False
    elif problem == "unusable_text":
        bad["paragraphs"][0]["paragraph_text"] = " "
    elif problem == "broken_support_mapping":
        bad["question_decomposition"][0]["paragraph_support_idx"] = 99
    elif problem == "unanswerable":
        bad["answerable"] = False
    result = run_fixture(tmp_path, records)
    assert result["manifest"]["selected_ids"] == ["2hop_fixture"]
    assert result["audit"]["eligible_count"] == 1
    assert problem in {item["reason"] for item in result["audit"]["exclusions"]}
    assert (tmp_path / "run" / "audit.json").exists()


@pytest.mark.parametrize("ranking,reason", [
    ([], "empty_ranking"),
    ([(0, 1.0), (0, 0.0)], "duplicate_ranked_idx"),
    ([(99, 1.0)], "unknown_ranked_idx"),
    ([(0, 1.0)], "incomplete_ranking"),
    ([(i, float("nan")) for i in range(20)], "nonfinite_score"),
])
def test_failed_outputs_keep_question_in_denominator_and_block_completed_table(tmp_path, ranking, reason):
    result = run_fixture(tmp_path, methods={"fixture": lambda query: ranking})
    assert result["status"] == "incomplete"
    assert result["summary"]["methods"]["fixture"]["count"] == 1
    assert result["per_question"][0]["metrics"] == {
        "recall@5": 0.0, "recall@10": 0.0,
        "complete_support@5": 0.0, "complete_support@10": 0.0,
        "ndcg@5": 0.0, "ndcg@10": 0.0,
    }
    assert result["failures"][0]["reason"] == reason
    assert "INCOMPLETE" in (tmp_path / "run" / "results.md").read_text(encoding="utf-8")


def test_stratum_shortfall_and_malformed_lines_are_explicit_and_do_not_shrink_sample(tmp_path):
    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    source.write_text(json.dumps(question()) + "\nnot json\n", encoding="utf-8")
    result = run_experiment(source, tmp_path / "run")
    assert result["status"] == "incomplete"
    assert result["audit"]["exclusions"][0]["reason"] == "malformed_json"
    assert "2-hop: requested 34, available 1" in result["failures"][0]["reason"]
    assert result["rankings"] == []
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["status"] == "incomplete"


@pytest.mark.parametrize("tamper", ["source", "repeated_id", "content_hash", "strata", "smoke_size"])
def test_manifest_replay_rejects_changed_input_or_invalid_membership(tmp_path, tamper):
    run_fixture(tmp_path)
    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    manifest_path = tmp_path / "run" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    smoke_size = None
    if tamper == "source":
        source.write_text(source.read_text().replace("secret answer", "changed answer"))
    elif tamper == "repeated_id":
        manifest["selected_ids"] *= 2
    elif tamper == "content_hash":
        manifest["selected_content_sha256"]["2hop_fixture"] = "wrong"
    elif tamper == "strata":
        manifest["strata"]["2"] = 2
    elif tamper == "smoke_size":
        smoke_size = 2
    manifest_path.write_text(json.dumps(manifest))
    result = run_experiment(source, tmp_path / "replay", manifest_path=manifest_path, smoke_size=smoke_size)
    assert result["status"] == "incomplete"
    assert result["rankings"] == []
    assert result["failures"][0]["stage"] == "preparation"


def test_saved_artifacts_recompute_table_and_trace_source_paragraphs(tmp_path):
    result = run_fixture(tmp_path)
    run = tmp_path / "run"
    rows = [json.loads(line) for line in (run / "per_question.jsonl").read_text().splitlines()]
    assert rows == result["per_question"]
    assert rows[0]["gold_support_idxs"] == [0, 7]
    assert result["summary"]["methods"]["bm25"]["recall@5"] == sum(row["metrics"]["recall@5"] for row in rows) / len(rows)
    assert result["summary"]["candidate_recall@20"] == 1.0
    assert result["summary"]["per_hop"]["bm25"]["2"]["count"] == 1
    assert "| bm25 | 1 | 0.500000 | 1.000000 | 0.000000 | 1.000000 |" in (run / "results.md").read_text()
    candidates = [json.loads(line) for line in (run / "candidates.jsonl").read_text().splitlines()]
    assert candidates[0]["paragraph_id"] == "musique:train:2hop_fixture:p0"
    assert candidates[0]["text"] == "neutral candidate"
    assert candidates[0]["title"] == "unmatched"
    metadata = json.loads((run / "metadata.json").read_text())
    assert metadata["source"]["sha256"] == result["manifest"]["source"]["sha256"]
    assert len(metadata["manifest_sha256"]) == 64
    assert metadata["timings_seconds"]["total"] > 0


def test_gold_and_titles_never_affect_inference_or_bm25_rankings(tmp_path):
    from dataclasses import asdict

    original = question()
    original["question"] = "CAFÉ_éclair"
    original["paragraphs"][8]["paragraph_text"] = "café-éclair"
    left = tmp_path / "original"
    left.mkdir()
    before = run_fixture(left, [original])
    changed = question(supports=(10, 11))
    changed["question"] = original["question"]
    changed["paragraphs"][8]["paragraph_text"] = "café-éclair"
    changed["answer"] = "different secret"
    changed["answer_aliases"] = ["different hidden alias"]
    for paragraph in changed["paragraphs"]:
        paragraph["title"] = "CAFÉ_éclair in every title"
    right = tmp_path / "changed"
    right.mkdir()
    after = run_fixture(right, [changed])
    assert before["rankings"][0]["ranking"] == after["rankings"][0]["ranking"]
    assert before["rankings"][0]["ranking"][0]["idx"] == 11
    assert before["rankings"][0]["ranking"][0]["score"] == pytest.approx(5.129898714923073)
    assert before["rankings"][0]["input_sha256"] == after["rankings"][0]["input_sha256"]
    observed = []
    def inspect(query):
        observed.append(asdict(query))
        return [(candidate.idx, 0.0) for candidate in query.candidates]
    inspected = tmp_path / "inspected"
    inspected.mkdir()
    run_fixture(inspected, [changed], methods={"inspect": inspect})
    assert set(observed[0]) == {"question_id", "question", "candidates"}
    assert all(set(p) == {"idx", "paragraph_id", "text"} for p in observed[0]["candidates"])


def test_zero_lexical_tokens_produce_zero_scores_instead_of_library_division_failure(tmp_path):
    record = question()
    for paragraph in record["paragraphs"]:
        paragraph["paragraph_text"] = "!!! --"
    result = run_fixture(tmp_path, [record])
    assert result["status"] == "complete"
    assert [(p["idx"], p["score"]) for p in result["rankings"][0]["ranking"]] == [(i, 0.0) for i in range(20)]


def test_ranked_indices_cannot_cross_question_scope_and_failures_keep_both_questions(tmp_path):
    other = question("2hop_second")
    for paragraph in other["paragraphs"]:
        paragraph["idx"] += 100
    for step in other["question_decomposition"]:
        step["paragraph_support_idx"] += 100
    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    source.write_text(json.dumps(question()) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    result = run_experiment(source, tmp_path / "run", strata={2: 2},
                            methods={"fixture": lambda query: [(i, 0.0) for i in range(20)]})
    assert result["status"] == "incomplete"
    assert result["summary"]["methods"]["fixture"]["count"] == 2
    assert result["summary"]["methods"]["fixture"]["recall@5"] == 0.25
    assert result["failures"][0]["question_id"] == "2hop_second"
    assert result["failures"][0]["reason"] == "unknown_ranked_idx"


def test_cli_runs_the_public_experiment_and_records_reproduction_arguments(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    source = tmp_path / "musique_ans_v1.0_train.jsonl"
    source.write_text(json.dumps(question()) + "\n", encoding="utf-8")
    command = [sys.executable, "-m", "hyde_align", "--input", str(source), "--output", str(tmp_path / "cli"), "--strata", "2:1"]
    completed = subprocess.run(command, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "complete"
    reproduction = json.loads((tmp_path / "cli" / "reproduce.json").read_text())
    assert reproduction["input_path"] == str(source.resolve())
    assert reproduction["manifest_path"] == str((tmp_path / "cli" / "manifest.json").resolve())


def test_existing_run_cannot_be_overwritten_with_stale_or_changed_results(tmp_path):
    run_fixture(tmp_path)
    summary_path = tmp_path / "run" / "summary.json"
    original = summary_path.read_bytes()
    with pytest.raises(FileExistsError, match="new output directory"):
        run_experiment(tmp_path / "musique_ans_v1.0_train.jsonl", tmp_path / "run", strata={2: 1})
    assert summary_path.read_bytes() == original


@pytest.mark.parametrize("problem", ["wrong_split", "provenance_hash"])
def test_input_identity_must_match_the_training_release_and_declared_provenance(tmp_path, problem):
    source = tmp_path / ("musique_ans_v1.0_dev.jsonl" if problem == "wrong_split" else "musique_ans_v1.0_train.jsonl")
    source.write_text(json.dumps(question()) + "\n", encoding="utf-8")
    result = run_experiment(source, tmp_path / "run", strata={2: 1},
                            provenance={"sha256": "wrong"} if problem == "provenance_hash" else None)
    assert result["status"] == "incomplete"
    assert result["rankings"] == []
