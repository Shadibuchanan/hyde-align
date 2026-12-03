"""Rerun an optional neural reranker against the archived complete top ten for one question."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from pipeline import HERE, ROOT, json_rows, keyed, paragraph_pool


def rank(question, context, model, directory):
    pairs = [(question, ((p["title"] or "") + "\n" + p["text"]).strip()) for p in context]
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    lengths = [len(e.ids) for e in tokenizer.encode_batch(pairs)]
    tokenizer.enable_truncation(max_length=512, strategy="longest_first")
    pad = "<pad>" if model == "bge" else "[PAD]"
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad), pad_token=pad)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2 if model == "bge" else 3
    options.inter_op_num_threads = 1
    if model == "bge":
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"])
    order = sorted(range(len(pairs)), key=lengths.__getitem__) if model == "bge" else list(range(len(pairs)))
    batch_size = 2 if model == "bge" else 10
    logits = np.empty(len(context))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        encoded = tokenizer.encode_batch([pairs[i] for i in indices])
        features = {"input_ids": [e.ids for e in encoded], "attention_mask": [e.attention_mask for e in encoded]}
        if model == "minilm":
            features["token_type_ids"] = [e.type_ids for e in encoded]
        inputs = {name: np.asarray(values, dtype=np.int64) for name, values in features.items()}
        logits[indices] = session.run(None, inputs)[0][:, 0]
    return logits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["bge", "minilm"])
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("dataset", choices=["musique", "qasper"])
    parser.add_argument("question_id")
    args = parser.parse_args()
    key = (args.dataset, args.question_id)
    with gzip.open(HERE.parent / "retrieval-comparison/pools.json.gz", "rt", encoding="utf8") as file:
        pools = json.load(file)
    q = keyed(pools["questions"])[key]
    ctx = paragraph_pool(q, pools, keyed(json_rows(ROOT / "results/final/observations.jsonl"))[key]["candidate_ids"])
    actual = rank(q["question"], ctx, args.model, args.model_directory)
    saved = keyed(json_rows(HERE / "decisions.jsonl"))[key]["reranker_logits"][args.model]
    np.testing.assert_allclose(actual, saved, atol=1e-4, rtol=1e-5)
    print("Verified all ten reranker logits.")
