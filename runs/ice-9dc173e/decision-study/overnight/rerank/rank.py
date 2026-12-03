"""Rank the frozen ten passages independently and return five in retrieval order."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
PIN = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {"onnx/model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
         "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"}
COHORTS = {"dev": "validation", "confirmation": "confirmation-inputs"}
DATASETS = ("musique", "qasper")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, contents):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(contents.encode("utf8"))
    temporary.replace(path)


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def rank():
    for name, expected in FILES.items():
        assert digest(HERE / "model" / Path(name).name) == expected, name
    vocabulary = HERE / "model/tokenizer.json"
    full_tokenizer = Tokenizer.from_file(str(vocabulary))
    full_tokenizer.no_padding()
    full_tokenizer.no_truncation()
    tokenizer = Tokenizer.from_file(str(vocabulary))
    tokenizer.enable_truncation(max_length=512, strategy="longest_first")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(HERE / "model/model.onnx"), options, providers=["CPUExecutionProvider"])

    def predict(pairs):
        encodings = tokenizer.encode_batch(pairs)
        features = {name: np.asarray([getattr(e, attr) for e in encodings], dtype=np.int64)
                    for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                       ("token_type_ids", "type_ids"))}
        scores = model.run(["logits"], features)[0]
        assert scores.shape == (len(pairs), 1) and np.isfinite(scores).all()
        return scores[:, 0].tolist(), features["attention_mask"].sum(axis=1).tolist()

    question = "How many people live in Berlin?"
    examples = [(question, "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers."),
                (question, "Berlin is well known for its museums.")]
    example_scores, _ = predict(examples)
    np.testing.assert_allclose(example_scores, [8.607138, -4.320078], atol=0.002, rtol=0)
    decisions, traces, input_hashes = [], [], {}
    for cohort, folder in COHORTS.items():
        root = STUDY / folder
        freeze = json.loads((root / "frozen.json").read_bytes())
        for ds in DATASETS:
            path = root / (ds + ".jsonl")
            audit = json.loads((root / (ds + "-audit.json")).read_bytes())
            input_hashes[f"{cohort}/{ds}"] = digest(path)
            assert digest(path) == audit["sha256_output"]
            rows = jsonl(path)
            assert [r["question_id"] for r in rows] == freeze[ds]["selected_ids"] and len(rows) == 60
            for row in rows:
                ctx = row["context"]
                ids = [p["paragraph_id"] for p in ctx]
                assert len(ids) == len(set(ids)) == len({p["idx"] for p in ctx}) == 10
                assert ctx == sorted(ctx, key=lambda p: (-p["score"], p["idx"]))
                pairs = [(row["question"], (p["title"] + "\n" + p["text"]).strip()) for p in ctx]
                sizes = [len(e.ids) for e in full_tokenizer.encode_batch(pairs)]
                scores, used = predict(pairs)
                assert used == [min(n, 512) for n in sizes]
                by_score = sorted(range(10), key=lambda pos: (-scores[pos], pos))
                chosen = sorted(by_score[:5])
                decision = dict(cohort=cohort, dataset=ds, qid=row["question_id"], indices=chosen)
                decisions.append(decision)
                traces.append(dict(**decision, paragraph_ids=ids, selected_ids=[ids[pos] for pos in chosen],
                                   logits=scores, input_tokens=sizes, tokens_used=used))
            print(f"Scored {cohort}/{ds}", flush=True)
    assert len({(r["dataset"], r["qid"]) for r in decisions}) == len(decisions) == 240
    for name, rows in (("scores", traces), ("selections", decisions)):
        write(HERE / (name + ".jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    provenance = dict(model=MODEL, revision=PIN, model_file_sha256=FILES, input_sha256=input_hashes,
                      runtime=ort.__version__, provider=model.get_providers(), tokenizer=tokenizers.__version__,
                      numpy=np.__version__, python=platform.python_version(), intra_threads=3, inter_threads=1,
                      encoding="(question, (title + newline + text).strip()), longest_first, max 512 including special tokens",
                      ordering="descending raw logit, retrieved position tie-break; selected five in retrieval order",
                      input_rows=len(decisions), input_pairs=10 * len(decisions), example_logits=example_scores,
                      source_sha256=digest(Path(__file__)), selection_sha256=digest(HERE / "selections.jsonl"),
                      scores_sha256=digest(HERE / "scores.jsonl"))
    write(HERE / "provenance.json", json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    rank()
