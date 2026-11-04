"""Run an auditable supplied-context experiment."""

import json
import hashlib
import platform
import sys
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from dataclasses import asdict
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter

from .artifacts import results_table, write_json, write_jsonl
from .data import digest, freeze_manifest, inference_view, load_records, source_identity, validate_manifest
from .evaluation import aggregate, metrics, validate_ranking
from .retrieval import bm25
from .dense import MODEL_ID, MODEL_REVISION
from . import qasper


def run_experiment(input_path, output_dir, *, seed=42, strata=None, methods=None,
                   manifest_path=None, smoke_size=None, provenance=None, dense_encoder=None,
                   embedding_cache=None, model_id=MODEL_ID, model_revision=MODEL_REVISION,
                   model_path=None, model_cache=None, device="cpu", batch_size=32,
                   benchmark="musique", sample_size=100, hyde_cache=None):
    started = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Choose a new output directory; existing run artifacts are immutable.")
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = {}
    try:
        if benchmark == "qasper":
            records, audit = qasper.load_records(input_path)
        else:
            records, audit = load_records(input_path)
        (output_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        if benchmark == "qasper" and manifest_path is None:
            manifest = qasper.freeze_manifest(records, qasper.source_identity(input_path), seed, sample_size)
        elif benchmark == "qasper":
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            qasper.validate_manifest(manifest, records, qasper.source_identity(input_path))
        elif manifest_path is None:
            manifest = freeze_manifest(records, source_identity(input_path, provenance), seed, {2: 34, 3: 33, 4: 33} if strata is None else strata)
        else:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            validate_manifest(manifest, records, source_identity(input_path, provenance))
        if smoke_size is not None and (type(smoke_size) is not int or not 0 < smoke_size <= len(manifest["selected_ids"])):
            raise ValueError("smoke_size must be between 1 and the frozen manifest size")
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        by_id = {row["id"]: row for row in records}
        evaluation_ids = manifest["selected_ids"] if smoke_size is None else manifest["selected_ids"][:smoke_size]
        selected = [by_id[question_id] for question_id in evaluation_ids]
        methods = methods or {"bm25": bm25}
        if not isinstance(methods, dict):
            from .dense import DenseRetriever, HydeRetriever, SentenceTransformerEncoder
            names = methods.split(",") if isinstance(methods, str) else list(methods)
            if not names or len(set(names)) != len(names) or set(names) - {"bm25", "dense", "hyde"}:
                raise ValueError("pick methods only once from bm25,dense,hyde")
            available = {"bm25": bm25}
            if "dense" in names or "hyde" in names:
                encoder = dense_encoder if dense_encoder is not None else SentenceTransformerEncoder(
                    model_id=model_id, model_revision=model_revision, model_path=model_path,
                    model_cache=model_cache, device=device, batch_size=batch_size)
                available["dense"] = DenseRetriever(encoder, model_id=model_id,
                                                     model_revision=model_revision, embedding_cache=embedding_cache)
            if "hyde" in names:
                if hyde_cache is None:
                    raise ValueError("HyDE needs --hyde-cache")
                available["hyde"] = HydeRetriever(encoder, hyde_cache, model_id=model_id,
                                                  model_revision=model_revision, embedding_cache=embedding_cache)
            methods = {name: available[name] for name in names}
    except Exception as error:
        failures = [{"stage": "preparation", "reason": str(error), "error_type": type(error).__name__}]
        summary = {"status": "incomplete", "methods": {}}
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        (output_dir / "results.md").write_text("INCOMPLETE: preparation failed; see failures.json.\n", encoding="utf-8")
        return {"status": "incomplete", "audit": audit, "failures": failures,
                "rankings": [], "per_question": [], "summary": summary}
    rankings, per_question, failures = [], [], []
    method_configuration = {name: deepcopy(getattr(method, "configuration", getattr(method, "metadata", {"implementation": "caller supplied"})))
                            for name, method in methods.items()}
    preparation_seconds = perf_counter() - started
    retrieval_seconds = {name: 0.0 for name in methods}
    evaluation_seconds = 0.0
    manifest_sha256 = digest(manifest)
    candidates = []
    group_key = "answer_type" if benchmark == "qasper" else "hop"
    for row in selected:
        query = qasper.inference_view(row) if benchmark == "qasper" else inference_view(row)
        source_paragraphs = {p["idx"]: p for p in row["paragraphs"]}
        for candidate in query.candidates:
            candidates.append({"question_id": row["id"], "idx": candidate.idx, "paragraph_id": candidate.paragraph_id,
                               "text": candidate.text, "title": source_paragraphs[candidate.idx].get("title"),
                               "text_sha256": hashlib.sha256(candidate.text.encode("utf-8")).hexdigest()})
        gold = {p["idx"] for p in row["paragraphs"] if p["is_supporting"]}
        gold_sets = [set(s) for s in row["gold_sets"]] if benchmark == "qasper" else [gold]
        group = row["answer_type"] if benchmark == "qasper" else len(row["question_decomposition"])
        for name, retrieve in methods.items():
            retrieval_start = perf_counter()
            try:
                ranking = list(retrieve(query))
                validate_ranking(ranking, {p.idx for p in query.candidates})
                ranking = sorted(ranking, key=lambda item: (-item[1], item[0]))
            except Exception as error:
                failures.append({"question_id": row["id"], "method": name,
                                 "reason": str(error), "error_type": type(error).__name__})
                ranking = []
            retrieval_seconds[name] += perf_counter() - retrieval_start
            evaluation_start = perf_counter()
            candidate_ids = {p.idx: p.paragraph_id for p in query.candidates}
            rankings.append({"question_id": row["id"], "method": name,
                             "manifest_sha256": manifest_sha256,
                             "input_sha256": digest(asdict(query)),
                             "ranking": [{"idx": idx, "paragraph_id": candidate_ids[idx], "score": float(score)} for idx, score in ranking]})
            scores = [metrics([idx for idx, score in ranking], g) for g in gold_sets]
            per_question.append({"question_id": row["id"], "method": name,
                                 group_key: group,
                                 "manifest_sha256": manifest_sha256,
                                 "gold_support_idxs": sorted(gold), "candidate_count": len(query.candidates),
                                 "status": "complete" if ranking else "failed",
                                 "metrics": {key: max(s[key] for s in scores) for key in scores[0]}})
            if benchmark == "qasper":
                per_question[-1]["gold_sets"] = [sorted(g) for g in gold_sets]
            evaluation_seconds += perf_counter() - evaluation_start
    status = "incomplete" if failures else "complete"
    summary = {"status": status, "evaluation_ids": evaluation_ids, "manifest_sha256": manifest_sha256,
               "scores_are_diagnostic": bool(failures), "candidate_recall@20": 1.0,
               "candidate_recall@20_interpretation": "supplied-context integrity ceiling",
               "subset_name": "full-manifest" if smoke_size is None else f"frozen-prefix-{smoke_size}-smoke", "methods": {
        name: aggregate([row for row in per_question if row["method"] == name]) for name in methods
    }, "per_" + group_key: {name: {
        str(g): aggregate([row for row in per_question if row["method"] == name and row[group_key] == g])
        for g in sorted({row[group_key] for row in per_question})
    } for name in methods}}
    if benchmark == "qasper":
        del summary["candidate_recall@20"], summary["candidate_recall@20_interpretation"]
        summary["candidate_recall"] = 1.0
        summary["candidate_recall_interpretation"] = "the retrieval pool has all paragraphs and captions from the paper"
        multi = [row for row in per_question if min(len(g) for g in row["gold_sets"]) > 1]
        if multi:
            summary["multi_evidence"] = {name: aggregate([row for row in multi if row["method"] == name]) for name in methods}
    method_metadata = {name: getattr(method, "metadata", {"implementation": "caller supplied"}) for name, method in methods.items()}
    configuration = {"seed": manifest["seed"], "strata": manifest.get("strata"), "methods": method_configuration,
                     "subset_name": summary["subset_name"], "tie_break": "score descending then original numeric paragraph idx ascending",
                     "retrieval_scope": "question-local supplied paragraphs", "include_titles": False,
                     "metrics": {"recall@k": "count of gold supports in first k unique candidates / count of gold supports",
                                 "complete_support@k": "1 if first k candidates contain all gold supports, else 0",
                                 "ndcg@k": "sum of 1/log2(rank+1) over gold supports in first k / same sum for the first min(k, gold count) ranks",
                                 "cutoffs": [5, 10], "aggregation": "question macro-average", "failure_scores": 0.0}}
    if benchmark == "qasper":
        configuration.update({"benchmark": "qasper", "sample_size": manifest["size"],
                              "retrieval_scope": "all paragraphs and captions from the question's paper",
                              "evidence_sets": "use the best score from the question's annotated evidence sets",
                              "multi_evidence": "questions where every evidence set has 2 or more paragraphs"})
    config_sha256 = digest(configuration)
    summary["config_sha256"] = config_sha256
    for row in rankings + per_question:
        row["config_sha256"] = config_sha256
    write_jsonl(output_dir / "rankings.jsonl", rankings)
    write_jsonl(output_dir / "per_question.jsonl", per_question)
    write_jsonl(output_dir / "candidates.jsonl", candidates)
    for name, method in methods.items():
        if hasattr(method, "windows"):
            write_jsonl(output_dir / f"{name}_windows.jsonl", method.windows)
    write_jsonl(output_dir / "questions.jsonl", ({"question_id": row["id"], "question": row["question"]} for row in selected))
    write_json(output_dir / "config.json", configuration)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    (output_dir / "results.md").write_text(results_table(summary), encoding="utf-8")
    code_root = Path(__file__).resolve().parents[2]
    def git_output(*args):
        try:
            return subprocess.check_output(["git", "-C", str(code_root), *args], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"
    metadata = {"status": status, "started_at_utc": started_at, "source": manifest["source"],
                "manifest_sha256": manifest_sha256, "config_sha256": config_sha256, "methods": method_metadata,
                "environment": {"python": sys.version, "platform": platform.platform(),
                                "packages": {dist.metadata["Name"]: dist.version for dist in distributions()}},
                "code": {"commit": git_output("rev-parse", "HEAD"), "working_tree_status": git_output("status", "--short")},
                "timings_seconds": {"preparation": preparation_seconds, "retrieval_including_index_or_embedding": retrieval_seconds,
                                    "evaluation": evaluation_seconds, "total": perf_counter() - started},
                "timing_note": "Method calls include method preprocessing; dense method metadata may separate model loading and embedding. Total excludes final metadata/reproduction file writes."}
    write_json(output_dir / "metadata.json", metadata)
    write_json(output_dir / "reproduce.json", {
        "input_path": str(Path(input_path).resolve()), "manifest_path": str((output_dir / "manifest.json").resolve()),
        "smoke_size": smoke_size, "methods": list(methods), "source_sha256": manifest["source"]["sha256"],
        "benchmark": benchmark, "hyde_cache": str(hyde_cache) if hyde_cache else None,
        "dense_options": {"model_id": model_id, "model_revision": model_revision, "model_path": str(model_path) if model_path else None,
                          "model_cache": str(model_cache) if model_cache else None, "device": device,
                          "batch_size": batch_size, "embedding_cache": str(embedding_cache) if embedding_cache else None},
        "instructions": "Install the pinned project dependencies, use the recorded code commit/configuration, then run with this input and manifest into a new output directory. Custom Python methods must be supplied again; metadata.json identifies them.",
    })
    return {"status": status, "manifest": manifest, "audit": audit, "failures": failures,
            "rankings": rankings, "per_question": per_question, "summary": summary, "metadata": metadata}


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Run the same paragraph retrieval experiment on MuSiQue-Ans or QASPER.")
    parser.add_argument("--input", required=True, type=Path, help="MuSiQue-Ans v1.0 JSONL file or QASPER v0.3 JSON file")
    parser.add_argument("--output", required=True, type=Path, help="artifact directory")
    parser.add_argument("--manifest", type=Path, help="replay an existing frozen manifest")
    parser.add_argument("--provenance", type=Path, help="JSON object identifying acquisition source and hashes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strata", default="2:34,3:33,4:33", help="hop:count pairs; defaults to the milestone 100")
    parser.add_argument("--smoke-size", type=int, help="evaluate this prefix of the full frozen manifest")
    parser.add_argument("--methods", default="bm25", help="method names separated by commas: bm25,dense,hyde")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION, help="pinned model and tokenizer commit SHA")
    parser.add_argument("--model-path", type=Path, help="verified local model with download-manifest.json")
    parser.add_argument("--model-cache", type=Path, help="Hugging Face model download cache")
    parser.add_argument("--embedding-cache", type=Path, help="optional reusable token-window embeddings")
    parser.add_argument("--device", default="cpu", help="explicit torch device, e.g. cpu or cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--benchmark", default="musique", choices=["musique", "qasper"])
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--hyde-cache", type=Path, help="hyde.jsonl made by hyde_align.hyde or hyde_align.stage_a")
    args = parser.parse_args(argv)
    try:
        strata = {int(hop): int(count) for hop, count in (pair.split(":") for pair in args.strata.split(","))}
        provenance = json.loads(args.provenance.read_text(encoding="utf-8")) if args.provenance else None
    except (ValueError, OSError) as error:
        parser.error(str(error))
    result = run_experiment(args.input, args.output, seed=args.seed, strata=strata,
                            manifest_path=args.manifest, smoke_size=args.smoke_size, provenance=provenance,
                            methods=args.methods, model_id=args.model_id, model_revision=args.model_revision,
                            model_path=args.model_path, model_cache=args.model_cache, embedding_cache=args.embedding_cache,
                            device=args.device, batch_size=args.batch_size, benchmark=args.benchmark,
                            sample_size=args.sample_size, hyde_cache=args.hyde_cache)
    print(json.dumps(result["summary"], indent=2))
    return 0 if result["status"] == "complete" else 1
