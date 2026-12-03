"""Publish the complete Qwen three-arm comparison independent of optional later stages."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    examples=[json.loads(line) for line in (HERE/"second-reader/per_question.jsonl").read_bytes().splitlines()]
    assert len(examples)==len({(r["cohort"],r["dataset"],r["qid"]) for r in examples})==240
    lines=["# Qwen answers from five selected paragraphs","",
           "All 240 questions have outputs from the same local Qwen2.5-1.5B-Instruct Q4_K_M reader in all three conditions. Within each question the methods supplied five paragraphs from the same ten. Exact match counts normalized reference matches. F1 gives partial credit for answer-token overlap. Intervals use 20,000 paired draws of MuSiQue question families or QASPER papers.","",
           "| Cohort | Dataset | F1, first five | F1, MS MARCO | F1, Jev | Jev − MS MARCO F1 points (95% CI) | Exact matches, first / MS MARCO / Jev |",
           "|---|---|---:|---:|---:|---:|---:|"]
    output={}
    for c in ("dev","confirmation"):
        for d in ("musique","qasper"):
            rows=[r for r in examples if (r["cohort"],r["dataset"])==(c,d)]
            assert len(rows)==60
            arm_names=("first_five","cross_encoder","jev_map")
            means={a:np.mean([r["arms"][a]["f1"] for r in rows]) for a in arm_names}
            em={a:sum(int(r["arms"][a]["exact_match"]) for r in rows) for a in arm_names}
            comparisons={}
            for a in arm_names[:2]:
                by_group=defaultdict(list)
                for r in rows:
                    by_group[r["group"]].append(r["arms"]["jev_map"]["f1"]-r["arms"][a]["f1"])
                groups=sorted(by_group)
                ix=np.random.default_rng(9137).integers(len(groups),size=(20000,len(groups)))
                sums=np.array([sum(by_group[g]) for g in groups])
                n=np.array([len(by_group[g]) for g in groups])
                interval=100*np.quantile(sums[ix].sum(axis=1)/n[ix].sum(axis=1),[.025,.975])
                comparisons[a]=dict(delta_pp=100*(means["jev_map"]-means[a]),ci=interval.tolist())
            z=comparisons["cross_encoder"]
            lines.append(f'| {c} | {d} | {100*means["first_five"]:.2f}% | {100*means["cross_encoder"]:.2f}% | {100*means["jev_map"]:.2f}% | {z["delta_pp"]:+.2f} ({z["ci"][0]:+.2f}, {z["ci"][1]:+.2f}) | {em["first_five"]} / {em["cross_encoder"]} / {em["jev_map"]} |')
            output[c+"/"+d]={"means":means,"em":em,"jev_minus":comparisons}
    lines+=["","[Paired changes versus both controls](core-results.json) · [Per-question predictions](second-reader/per_question.jsonl).",""]
    (HERE/"core-results.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    (HERE/"core-results.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
