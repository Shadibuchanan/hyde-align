"""Fresh paired QASPER generations for raw HyDE and two fixed rank fusions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "followups"))
import answer_control as ac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    root = Path.cwd()
    code, source_hash = ac.canonical(root)
    cfg, old, candidates, plans, _ = ac.load_dataset(root, "qasper", code)
    rankings_path = HERE.parent / "fusion/qasper_top10.jsonl"
    fused = ac.read(rankings_path)
    ranks = {(r["question_id"], r["method"]): r["ranking"] for r in fused}
    assert len(old) == 100 and len(ranks) == len(fused) == 200
    assert set(ranks) == {(q, a) for q in old for a in ("two_way", "fusion")}
    assert ac.api(args.url + "/version")["version"] == cfg["vllm_version"]
    assert cfg["model"] in [m["id"] for m in ac.api(args.url + "/v1/models")["data"]]
    metadata = dict(config=cfg, scorer=source_hash, ranking_sha256=ac.sha(rankings_path.read_bytes()))
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2))

    @lru_cache(maxsize=None)
    def count(text):
        return ac.api(args.url + "/tokenize", dict(model=cfg["model"], prompt=text, add_special_tokens=False))["count"]

    def answer(task):
        q, arm, ranking = task
        prev = old[q]
        paper = prev["context"][0]["document"]
        ctx, tokens = ac.pack(ranking, candidates[q], cfg, count, paper)
        if arm == "raw":
            assert tokens == prev["context_tokens"] and ac.context_bytes(ctx) == ac.context_bytes(prev["context"])
        result = ac.generate(prev["question"], ctx, tokens, prev, cfg, code, args.url)
        return dict(result, arm=arm, question_id=q, paper=ctx[0]["paragraph_id"].rsplit(":", 1)[0],
                    context_sha256=ac.sha(ac.context_bytes(ctx)))

    tasks = []
    for i, plan in enumerate(plans):
        q = plan["question_id"]
        triplet = [(q, "raw", plan["raw"]), (q, "two_way", ranks[q, "two_way"]), (q, "fusion", ranks[q, "fusion"])]
        tasks.extend(triplet[i % 3:] + triplet[:i % 3])
    with (args.out / "answers.jsonl").open("x", encoding="utf-8") as out, ThreadPoolExecutor(6) as pool:
        for i, row in enumerate(pool.map(answer, tasks), 1):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i % 30 == 0:
                print(f"{i}/300", flush=True)
    dense = ac.indexed(ac.read(root / "runs/qasper-answers/dense.jsonl"))
    abstained = [q for q in old if dense[q]["insufficient"]]
    assert set(dense) == set(old) and len(abstained) == 12

    def retry(q):
        r = dense[q]
        assert r["references"] == old[q]["references"] and r["question"] == old[q]["question"]
        new = ac.generate(r["question"], r["context"], r["context_tokens"], r, cfg, code, args.url)
        return dict(new, question_id=q, arm="dense_retry", context_sha256=ac.sha(ac.context_bytes(r["context"])))

    with (args.out / "dense_retries.jsonl").open("x", encoding="utf-8") as out, ThreadPoolExecutor(6) as pool:
        for row in pool.map(retry, abstained):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
