"""Describe Gemma answer changes conditional on exact annotated coverage transitions."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    pairs={(r["cohort"],r["dataset"],r["qid"]):r["arms"] for r in rows(HERE/"reader/per_question.jsonl")}
    groups=defaultdict(list)
    for r in rows(HERE/"rerank/per_question.jsonl"):
        key=(r["cohort"],r["dataset"],r["qid"])
        a=pairs[key]
        old,new=a["first_five"],a["jev_map"]
        state=("complete" if r["first"]["complete"] else "incomplete","complete" if r["jev"]["complete"] else "incomplete")
        groups[(*key[:2],*state)].append((old,new))
    assert sum(map(len,groups.values()))==240
    lines=["# What happened to answers when Jev recovered missing evidence?","",
           "These paired Gemma outcomes compare the retriever’s first five with Jev’s five. Coverage describes whether the context contains an annotated support set. Each row conditions on both selectors’ observed outcomes and is descriptive.","",
           "| Cohort | Dataset | Coverage, first five → Jev | Questions | Mean F1, first → Jev | Exact matches, first → Jev | F1 wins / losses / ties |",
           "|---|---|---|---:|---:|---:|---:|"]
    for (c,d,old,new),sample in sorted(groups.items()):
        dif=[b["f1"]-a["f1"] for a,b in sample]
        means=[mean(p[i]["f1"] for p in sample)*100 for i in range(2)]
        em=[sum(bool(p[i]["exact_match"]) for p in sample) for i in range(2)]
        outcomes=[sum(v>1e-12 for v in dif),sum(v< -1e-12 for v in dif),sum(abs(v)<=1e-12 for v in dif)]
        lines.append(f"| {c} | {d} | {old} → {new} | {len(sample)} | {means[0]:.1f}% → {means[1]:.1f}% | {em[0]} → {em[1]} | {' / '.join(map(str,outcomes))} |")
    lines+=["","A score tie can include two different answers with the same token F1. These counts do not identify what would happen if only one gold passage were changed. The [gold-assisted repair](oracle/summary.json) is a separate intervention.",""]
    (HERE/"answer-gains.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
