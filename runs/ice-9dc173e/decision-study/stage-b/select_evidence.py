"""Rerank frozen Stage A training pools. This program never reads gold labels."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
INPUT = RUN / "followups" / "ice-inputs" / "runs"
PIN = "9dc173e6c73febdfb0e7d18483685bfad68041a2"
STAGES = {"musique": "7418681", "qasper": "7419487"}
MANIFEST = {"musique": "milestone-100", "qasper": "qasper-100"}
MODEL_HASH = "a1ebdfe09dc81382cfabe64ddce946c1e75c9afaef0ec4e8d4f6d8274b23b48c"
TOKEN_HASH = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"


def rows(path):
    with path.open(encoding="utf8") as handle:
        yield from map(json.loads, handle)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Pool:
    qid: str
    cluster: str
    indices: list
    question: list
    passages: dict


def load_pools(dataset, tokenizer):
    source = INPUT / f"{dataset}-comparison-7417094"
    ranking = INPUT / f"full-{dataset}-filtered-{STAGES[dataset]}" / "rankings.jsonl"
    questions = {r["question_id"]: r["question"] for r in rows(source / "questions.jsonl")}
    texts = defaultdict(dict)
    for r in rows(source / "candidates.jsonl"):
        assert hashlib.sha256(r["text"].encode()).hexdigest() == r["text_sha256"]
        assert r["idx"] not in texts[r["question_id"]]
        texts[r["question_id"]][r["idx"]] = (r["paragraph_id"], r["text"])
    manifest = json.loads(subprocess.check_output(["git", "show", f"{PIN}:results/{MANIFEST[dataset]}/manifest.json"], cwd=HERE))
    assert "train" in manifest["source"]["filename"]
    pools = []
    for r in rows(ranking):
        assert r["method"] == "hyde"
        qid = r["question_id"]
        indices = [a["idx"] for a in r["ranking"][:10]]
        assert len(indices) == len(set(indices)) == 10
        for a in r["ranking"]:
            assert texts[qid][a["idx"]][0] == a["paragraph_id"]
        source_ids = {texts[qid][i][0].rsplit(":p", 1)[0] for i in indices}
        assert len(source_ids) == 1
        cluster = source_ids.pop() if dataset == "qasper" else qid
        question = tokenizer.encode(questions[qid], add_special_tokens=False).ids[:64]
        passages = {i: tokenizer.encode(texts[qid][i][1], add_special_tokens=False).ids[:80] for i in indices}
        pools.append(Pool(qid, cluster, indices, question, passages))
    assert [p.qid for p in pools] == manifest["selected_ids"]
    return pools, {str(p.relative_to(RUN)): digest(p) for p in [source / "questions.jsonl", source / "candidates.jsonl", ranking]}


class EvidenceScorer:
    def __init__(self):
        path = HERE / "model"
        assert digest(path / "model.onnx") == MODEL_HASH
        assert digest(path / "tokenizer.json") == TOKEN_HASH
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.cls, self.sep, self.pad = (self.tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self.pairs = 0

    def score(self, pool, prefix, candidates):
        head = [self.cls, *pool.question, self.sep]
        context = [t for p in prefix for t in [*p, self.sep]]
        inputs = [head + context + pool.passages[i] + [self.sep] for i in candidates]
        length = max(map(len, inputs))
        assert length <= 512
        ids = np.full((len(inputs), length), self.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for row, tokens in enumerate(inputs):
            ids[row, :len(tokens)] = tokens
            mask[row, :len(tokens)] = 1
            types[row, len(head):len(tokens)] = 1
        logits = self.model.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types})[0]
        assert logits.shape == (len(inputs), 1) and np.isfinite(logits).all()
        self.pairs += len(inputs)
        return dict(zip(candidates, logits[:, 0].tolist()))


def choose(pool, singleton, scorer, donor=None):
    picked = [max(singleton, key=singleton.get)]
    trace = []
    for size in range(1, 5):
        prefix = donor[:size] if donor is not None else [pool.passages[i] for i in picked]
        remaining = [i for i in pool.indices if i not in picked]
        scores = scorer.score(pool, prefix, remaining)
        picked.append(max(scores, key=scores.get))
        trace.append(scores)
    return picked, trace


def collect(dataset, scorer):
    pools, hashes = load_pools(dataset, scorer.tokenizer)
    singletons = [scorer.score(p, [], p.indices) for p in pools]
    joint = [choose(p, s, scorer) for p, s in zip(pools, singletons)]
    results = []
    for index, (pool, singleton) in enumerate(zip(pools, singletons)):
        following = [(index + step) % len(pools) for step in range(1, len(pools))]
        donor_idx = next(j for j in following if pools[j].cluster != pool.cluster)
        donor = pools[donor_idx]
        foreign, foreign_trace = choose(pool, singleton, scorer, [donor.passages[i] for i in joint[donor_idx][0]])
        result = dict(dataset=dataset, question_id=pool.qid, cluster=pool.cluster, donor=donor.qid,
                      pool=pool.indices, bypass=pool.indices[:5], independent=sorted(singleton, key=singleton.get, reverse=True)[:5],
                      joint=joint[index][0], foreign=foreign, singleton_scores=singleton,
                      joint_steps=joint[index][1], foreign_steps=foreign_trace)
        results.append(result)
    with (HERE / f"{dataset}_decisions.jsonl").open("w", encoding="utf8") as file:
        for row in results:
            file.write(json.dumps(row) + "\n")
    return hashes


if __name__ == "__main__":
    scorer = EvidenceScorer()
    evidence = {"onnxruntime": ort.__version__, "model_sha256": MODEL_HASH, "tokenizer_sha256": TOKEN_HASH}
    for dataset in STAGES:
        evidence[dataset] = collect(dataset, scorer)
        print(dataset, scorer.pairs, "cumulative pair evaluations", flush=True)
    evidence["pair_evaluations"] = scorer.pairs
    (HERE / "inference.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")
