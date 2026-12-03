"""Post hoc sensitivity analysis of complete-evidence differences by original cluster."""
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent


def sign_flip(deltas):
    observed=abs(sum(deltas))
    probabilities=Counter({0:1})
    for v in deltas:
        if v:
            updated=Counter()
            for s,w in probabilities.items():
                updated[s+v]+=w
                updated[s-v]+=w
            probabilities=updated
    return sum(count for score,count in probabilities.items() if abs(score)>=observed)/probabilities.total()


def main():
    for fixture in ([2,-1,3],[-2,0,1,1],[]):
        stats=[sum(s*v for s,v in zip(signs,fixture)) for signs in itertools.product((-1,1),repeat=len(fixture))]
        assert sign_flip(fixture)==sum(abs(s)>=abs(sum(fixture)) for s in stats)/len(stats)
    tests=[]
    for folder in ("rerank","bge"):
        cases=[json.loads(line) for line in (HERE/folder/"per_question.jsonl").read_bytes().splitlines()]
        for cohort,ds in itertools.product(("dev","confirmation"),("musique","qasper")):
            sums=defaultdict(int)
            used=[r for r in cases if (r["cohort"],r["dataset"])==(cohort,ds)]
            for r in used:
                sums[r["group"]]+=int(r["jev"]["complete"])-int(r["reranker"]["complete"])
            tests.append(dict(comparator=folder,cohort=cohort,dataset=ds,n=len(used),clusters=len(sums),
                              nonzero_clusters=sum(v!=0 for v in sums.values()),difference=sum(sums.values()),
                              p_two_sided=sign_flip(sums.values())))
    maximum=0.
    for i,test in enumerate(sorted(tests,key=lambda t:t["p_two_sided"])):
        maximum=max(maximum,(len(tests)-i)*test["p_two_sided"])
        test["p_holm_eight"]=min(1.,maximum)
    (HERE/"paired-check.json").write_text(json.dumps(tests,indent=2)+"\n",encoding="utf-8")
    lines=["# Cluster-level paired sign-flip sensitivity check","",
           "This post hoc check flips the sign of all within-question differences together for each MuSiQue family or QASPER paper. It tests the null that the joint distribution of group differences is symmetric under those independent sign flips. It is an observational sensitivity analysis. Holm correction covers these eight comparisons only.","",
           "| Dataset | Cohort | Comparator | Jev gain in questions | Clusters with a nonzero net difference | Two-sided p | Holm-adjusted p |",
           "|---|---|---|---:|---:|---:|---:|"]
    for t in tests:
        lines.append(f'| {t["dataset"]} | {t["cohort"]} | {t["comparator"]} | {t["difference"]:+} | {t["nonzero_clusters"]} | {t["p_two_sided"]:.4g} | {t["p_holm_eight"]:.4g} |')
    (HERE/"paired-check.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
