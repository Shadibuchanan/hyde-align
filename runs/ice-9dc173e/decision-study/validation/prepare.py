"""Export frozen top-ten evidence pools with original pinned CPU MiniLM retrieval."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from hyde_align import data, qasper
from hyde_align.dense import DenseRetriever, SentenceTransformerEncoder, MODEL_ID, MODEL_REVISION
from hyde_align.evaluation import validate_ranking

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def component_groups(records):
    # Graph components link questions that share at least one native subquestion ID.
    links = defaultdict(set)
    for q, r in records.items():
        for sub in r["question_decomposition"]:
            links[sub["id"]].add(q)
    groups = {}
    for q in sorted(records):
        if q in groups:
            continue
        pending = [q]
        groups[q] = q
        while pending:
            item = pending.pop()
            for sub in records[item]["question_decomposition"]:
                for neighbor in links[sub["id"]]:
                    if neighbor not in groups:
                        groups[neighbor] = q
                        pending.append(neighbor)
    return groups


def main(ds):
    frozen = json.loads((HERE / "frozen.json").read_bytes())
    for name, expected in frozen["sha256_source_code"].items():
        checkout_bytes = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(checkout_bytes).hexdigest() == expected, name
    assert Path(data.__file__).resolve() == (ROOT / "src/hyde_align/data.py").resolve()
    plan = frozen[ds]
    source = HERE / plan["source"]["filename"]
    assert sha(source) == plan["source"]["sha256"]
    loader = qasper if ds == "qasper" else data
    raw = {r["id"]: r for r in loader.load_records(source)[0]}
    records = {q: raw[q] for q in plan["selected_ids"]}
    assert len(records) == 60 and not set(records) & set(plan["train_ids"])
    assert all(data.digest(r) == plan["content_hashes"][q] for q, r in records.items())
    if ds == "qasper":
        groups = {q: r["paper_id"] for q, r in records.items()}
        train_data = json.loads((ROOT / "data/qasper-train-v0.3.json").read_bytes())
        train_ids = set(plan["train_ids"])
        train_papers = {p for p, doc in train_data.items() if any(q["question_id"] in train_ids for q in doc["qas"])}
        assert sum(q["question_id"] in train_ids for doc in train_data.values() for q in doc["qas"]) == 100
        assert not train_papers & set(groups.values())
    else:
        groups = component_groups(records)
        assert Counter(len(r["question_decomposition"]) for r in records.values()) == {2: 20, 3: 20, 4: 20}

    encoder = SentenceTransformerEncoder(model_id=MODEL_ID, model_revision=MODEL_REVISION, device="cpu", batch_size=32)
    retriever = DenseRetriever(encoder, embedding_cache=HERE / f"embeddings-{ds}")
    tmp = HERE / f"{ds}.jsonl.partial"
    short = []
    with tmp.open("w", encoding="utf8") as handle:
        for qid, record in records.items():
            query = loader.inference_view(record)
            paragraphs = {p["idx"]: p for p in record["paragraphs"]}
            ranking = retriever(query)
            validate_ranking(ranking, set(paragraphs))
            top = sorted(ranking, key=lambda item: (-item[1], item[0]))[:10]
            if len(top) < 10:
                short.append(qid)
            candidates = {p.idx: p for p in query.candidates}
            context = []
            for idx, score in top:
                p = candidates[idx]
                pid = p.paragraph_id
                if ds == "musique":
                    # Pinned inference_view hardcodes the train namespace. Correct only the exported ID.
                    assert pid == f"musique:train:{qid}:p{idx}"
                    pid = f"musique:dev:{qid}:p{idx}"
                context.append(dict(idx=idx, paragraph_id=pid, text=p.text, title=paragraphs[idx]["title"], score=score))
            if ds == "qasper":
                gold_sets, references = record["gold_sets"], record["answers"]
            else:
                gold_sets = [sorted(p["idx"] for p in paragraphs.values() if p["is_supporting"])]
                references = [record["answer"], *record["answer_aliases"]]
            row = dict(question_id=qid, question=query.question, context=context, group=groups[qid],
                       gold_sets=gold_sets, references=references, candidate_count=len(paragraphs))
            if ds == "qasper":
                row.update(paper_id=record["paper_id"], answer_type=record["answer_type"])
            else:
                row.update(hop=len(record["question_decomposition"]), subquestion_ids=[s["id"] for s in record["question_decomposition"]])
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    output = HERE / f"{ds}.jsonl"
    tmp.replace(output)
    audit = {"dataset": ds, "questions": len(records), "groups": len(set(groups.values())), "fewer_than_ten": short,
             "sha256_output": sha(output), "sha256_source": sha(source), "model": MODEL_ID, "revision": MODEL_REVISION,
             "train_question_overlap": 0, "manifest_sha256": plan["manifest_sha256"], "device": "cpu"}
    if ds == "qasper":
        audit.update(train_paper_overlap=0, training_papers=len(train_papers))
    (HERE / f"{ds}-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit))


if __name__ == "__main__":
    main(sys.argv[1])
