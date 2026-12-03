"""Post hoc accounting of the Jev-minus-BGE F1 difference by paired abstention."""
import json
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    rows=[json.loads(line) for line in (HERE/"per_question.jsonl").read_bytes().splitlines()]
    results=json.loads((HERE/"summary.json").read_bytes())
    assert results["status"]=="complete" and len(rows)==120
    lines=["# Where did the reader's F1 difference come from?","",
           "This descriptive breakdown partitions all 60 questions in each dataset by the scorer's abstention flag for each answer. Malformed JSON is scored according to the archived parser. A contribution is the sum of the paired F1 changes within one group, divided by all 60 questions. The contributions add to the overall difference. These groups are defined after the reader answers and do not establish a causal mediation effect.","",
           "| Dataset | Reader | Answer status | Questions | Contribution to full-sample F1 difference (points) | Exact answers, Jev / BGE |",
           "|---|---|---|---:|---:|---:|"]
    for ds in ("musique","qasper"):
        for size in ("3B","1.5B"):
            groups=defaultdict(list)
            for row in rows:
                if row["dataset"]!=ds:
                    continue
                j,b=[row["arms"][size+"/"+a] for a in ("jev","bge")]
                name={ (True,True):"Both abstained",(False,False):"Both answered",
                       (False,True):"Only Jev context answered",(True,False):"Only BGE context answered"}[bool(j["insufficient"]),bool(b["insufficient"])]
                groups[name].append((j,b))
            assert sum(map(len,groups.values()))==60
            full=0.
            for name,pairs in sorted(groups.items()):
                delta=sum(j["f1"]-b["f1"] for j,b in pairs)/60
                full+=delta
                em=[sum(int(p[i]["exact_match"]) for p in pairs) for i in (0,1)]
                lines.append(f"| {ds} | {size} | {name} | {len(pairs)} | {100*delta:+.2f} | {em[0]} / {em[1]} |")
            assert abs(full-results["strata"][ds][size]["paired"]["f1"]["delta"]) < 1e-9
    lines+=["","## Sensitivity to one question family or paper","",
            "Each range drops one original question family or paper at a time and recomputes the mean paired F1 difference on all other questions. It is a range across omissions, not a confidence interval.","",
            "| Dataset | Reader | Groups | Lowest remaining difference | Highest remaining difference |","|---|---|---:|---:|---:|"]
    for ds in ("musique","qasper"):
        for size in ("3B","1.5B"):
            by_group=defaultdict(list)
            for r in rows:
                if r["dataset"]==ds:
                    a=r["arms"]
                    by_group[r["group"]].append(a[size+"/jev"]["f1"]-a[size+"/bge"]["f1"])
            all_sum=sum(sum(values) for values in by_group.values())
            remaining=[100*(all_sum-sum(group))/(60-len(group)) for group in by_group.values()]
            lines.append(f"| {ds} | {size} | {len(remaining)} | {min(remaining):+.2f} | {max(remaining):+.2f} |")
    (HERE/"abstentions.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
