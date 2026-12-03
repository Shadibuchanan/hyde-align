"""Pair BGE and MiniLM row outcomes on exactly the same questions."""
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"rerank"))
from rank import COHORTS, DATASETS, jsonl, write
from score_support import bootstrap


def compare():
    mini={(r["cohort"],r["dataset"],r["qid"]):r for r in jsonl(HERE.parent/"rerank/per_question.jsonl")}
    bge={(r["cohort"],r["dataset"],r["qid"]):r for r in jsonl(HERE/"per_question.jsonl")}
    assert mini.keys()==bge.keys() and len(bge)==240
    output={}
    for c in COHORTS:
        for ds in DATASETS:
            ids=[k for k in bge if k[:2]==(c,ds)]
            groups=[bge[k]["group"] for k in ids]
            assert len(ids)==60 and all(all(mini[k][a]==bge[k][a] for a in ("group","first","jev","pool")) for k in ids)
            res={}
            for metric in ("complete","recall"):
                delta=[bge[k]["reranker"][metric]-mini[k]["reranker"][metric] for k in ids]
                res[metric]=dict(delta=mean(delta),ci95=bootstrap(delta,groups),
                                 bge_better=sum(x>0 for x in delta),mini_better=sum(x<0 for x in delta))
            res["jev_complete_when_both_rerankers_incomplete"]=sum(bge[k]["jev"]["complete"]==1 and
                    bge[k]["reranker"]["complete"]==mini[k]["reranker"]["complete"]==0 for k in ids)
            output[f"{c}/{ds}"]=res
    write(HERE/"bge_minus_minilm.json",json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    compare()
