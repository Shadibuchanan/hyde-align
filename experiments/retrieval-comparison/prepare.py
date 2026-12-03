"""Rebuild the frozen 120-question BM25 corpus from the two native dev releases."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hyde_align import data, qasper


# These are the byte hashes recorded when MiniLM generated the candidate lists.
SOURCES = {
    "musique": ("musique_ans_v1.0_dev.jsonl", "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"),
    "qasper": ("qasper-dev-v0.3.json", "2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93"),
}


def freeze_pools(source_dir, output):
    observed = [json.loads(line) for line in (ROOT / "results/final/observations.jsonl").read_bytes().splitlines()]
    documents = {}
    titles = {}
    questions = []
    for dataset, (filename, expected_hash) in SOURCES.items():
        source = source_dir / filename
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Source file differs from the dense run: {filename}")
        loader = qasper if dataset == "qasper" else data
        records = {row["id"]: row for row in loader.load_records(source)[0]}
        for measured in (row for row in observed if row["dataset"] == dataset):
            qid = measured["question_id"]
            row = records[qid]
            document = f"{dataset}/{row.get('paper_id', qid)}"
            chunks = {str(p["idx"]): p["paragraph_text"] for p in row["paragraphs"]}
            if document in documents and documents[document] != chunks:
                raise ValueError(f"Paragraphs differ between questions on {document}")
            documents[document] = chunks
            titles[document] = {str(p["idx"]): p["title"] for p in row["paragraphs"]}
            if dataset == "musique":
                gold_sets = [sorted(p["idx"] for p in row["paragraphs"] if p["is_supporting"])]
            else:
                gold_sets = row["gold_sets"]
            if gold_sets != measured["gold_sets"]:
                raise ValueError(f"Support labels differ from original measurements: {qid}")
            questions.append(dict(dataset=dataset, question_id=qid, question=row["question"], document=document))
    payload = json.dumps(dict(documents=documents, titles=titles, questions=questions), ensure_ascii=False, separators=(",", ":"))
    output.write_bytes(gzip.compress(payload.encode("utf-8"), mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "pools.json.gz")
    args = parser.parse_args()
    freeze_pools(args.source_dir, args.output)
