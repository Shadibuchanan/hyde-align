"""Score unseen candidates only. All input assembly and inference is annotation-blind."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
RERANK = HERE.parent / "rerank"
FILES = {"model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
         "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from map(json.loads, stream)


def full_sources(dataset, path):
    if dataset == "musique":
        return {r["id"]: {p["idx"]: (p["title"], p["paragraph_text"]) for p in r["paragraphs"]}
                for r in read_lines(path)}
    lookup = {}
    for paper in json.loads(path.read_bytes()).values():
        parts = [(s["section_name"], text) for s in paper["full_text"] for text in s["paragraphs"] if text.strip()]
        parts.extend((f["file"], f["caption"]) for f in paper["figures_and_tables"] if f["caption"].strip())
        paragraphs = dict(enumerate(parts))
        for question in paper["qas"]:
            lookup[question["question_id"]] = paragraphs
    return lookup


def prepare():
    examples = []
    for dataset in ("musique", "qasper"):
        previous = STUDY / "validation"
        plan = json.loads((previous / "frozen.json").read_bytes())[dataset]["source"]
        path = previous / plan["filename"]
        assert digest(path) == plan["sha256"]
        bundles = full_sources(dataset, path)
        for cohort, folder in (("dev", previous), ("confirmation", STUDY / "confirmation-inputs")):
            path = folder / (dataset + ".jsonl")
            assert digest(path) == json.loads((folder / (dataset + "-audit.json")).read_bytes())["sha256_output"]
            for r in read_lines(path):
                qid = r["question_id"]
                pool = bundles[qid]
                known = {p["idx"]: (p["title"], p["text"]) for p in r["context"]}
                assert len(pool) == r["candidate_count"] and len(known) == 10
                assert all(pool[k] == v for k, v in known.items())
                outside = {k: ((v[0] or "") + "\n" + v[1]).strip() for k, v in pool.items() if k not in known}
                examples.append((cohort, dataset, qid, r["question"], outside))
    assert len({(r[1], r[2]) for r in examples}) == len(examples) == 240
    return sorted(examples, key=lambda r: hashlib.sha256(r[2].encode()).digest())


def main():
    model_dir = RERANK / "model"
    for file, expected in FILES.items():
        assert digest(model_dir / file) == expected
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=512)
    tok.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
    examples = prepare()
    print(f"{len(examples)} questions; {sum(len(r[-1]) for r in examples)} outside candidate pairs", flush=True)
    run_id = digest(Path(__file__)) + FILES["model.onnx"]
    with closing(sqlite3.connect(HERE / "outside.sqlite3")) as db:
        db.execute("create table if not exists predictions (run text, cohort text, dataset text, qid text, scores text, primary key (run,cohort,dataset,qid))")
        for n, (cohort, dataset, qid, question, outside) in enumerate(examples, 1):
            key = (run_id, cohort, dataset, qid)
            if db.execute("select 1 from predictions where run=? and cohort=? and dataset=? and qid=?", key).fetchone():
                continue
            enc = {k: tok.encode(question, text) for k, text in outside.items()}
            order = sorted(enc, key=lambda k: len(enc[k].ids))
            scores = {}
            for offset in range(0, len(order), 8):
                ids = order[offset:offset + 8]
                length = max(len(enc[i].ids) for i in ids)
                for i in ids:
                    enc[i].pad(length)
                args = {name: np.array([getattr(enc[i], attr) for i in ids], dtype=np.int64)
                        for name, attr in (("input_ids","ids"),("token_type_ids","type_ids"),("attention_mask","attention_mask"))}
                logits = model.run(["logits"], args)[0][:, 0]
                assert len(ids) == len(logits) and np.isfinite(logits).all()
                scores.update(zip(ids, map(float, logits)))
            assert set(scores) == set(outside)
            db.execute("insert into predictions values (?,?,?,?,?)", (*key, json.dumps(scores)))
            db.commit()
            if n % 10 == 0 or n == 1:
                print(f"{n}/{len(examples)} committed", flush=True)


if __name__ == "__main__":
    main()
