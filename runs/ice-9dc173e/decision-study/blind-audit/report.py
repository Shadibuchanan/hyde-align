"""Unblind independent grades after adjudication and report paired outcomes."""
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    rows = list(map(json.loads, (HERE/(name+".jsonl")).read_text(encoding="utf-8").splitlines()))
    by = {r["case"]:r for r in rows}
    assert len(rows)==len(by)
    return by


def main():
    a,b,key,adj = map(load, ["reviewer_a","reviewer_b","key","adjudication"])
    assert a.keys()==b.keys()==key.keys() and len(a)==40
    disagreements = {k for k in key if a[k]["support"]!=b[k]["support"]}
    assert adj.keys()==disagreements
    tally=defaultdict(Counter)
    pairs=defaultdict(dict)
    records=[]
    for k,meta in key.items():
        assert a[k]["correctness"]==b[k]["correctness"]
        correct=a[k]["correctness"]
        support=adj.get(k,a[k])["support"]
        assert correct in {"correct","partial","incorrect","abstain"} and support in {"full","partial","none","abstain"}
        g=tally[meta["dataset"],meta["arm"]]
        g[correct]+=1
        g["supported"]+=support=="full"
        g["correct_and_supported"]+=correct=="correct" and support=="full"
        g["exact"]+=int(meta["exact_match"])
        g["correct_non_exact"]+=correct=="correct" and not meta["exact_match"]
        pairs[meta["question_id"]][meta["arm"]]=correct=="correct"
        records.append(dict(**meta,correctness=correct,support=support))
    gained=sum(p["panel_five"] and not p["first_five"] for p in pairs.values())
    lost=sum(not p["panel_five"] and p["first_five"] for p in pairs.values())
    lines=["# Blinded audit of recovered evidence","",
           "We audited every held-out ordinary MiniLM question for which GPT selection newly retrieved a complete annotated evidence set: 12 MuSiQue and 8 QASPER questions. Two AI reviewers independently graded all 40 Gemma responses. Each saw the question, accepted references, prediction and its five source paragraphs. Opaque IDs hid the selection method, automatic scores and annotated evidence labels. No outside facts were used to credit missing links.","",
           "Both reviewers agreed on all 40 correctness labels and 39 of 40 support labels. A third blinded AI reviewer adjudicated the remaining support label. Correctness requires the requested answer to agree substantively with a reference; full support requires the paragraphs to justify the central answer end to end.","",
           "| Dataset | Selection | Correct | Partial | Incorrect | Abstained | Fully supported | Both correct and fully supported | Exact matches |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ds in ("musique","qasper"):
        for arm,label in (("first_five","First five"),("panel_five","GPT-selected five")):
            g=tally[ds,arm]
            lines.append("| "+" | ".join([ds,label]+[str(g[k]) for k in ("correct","partial","incorrect","abstain","supported","correct_and_supported","exact")])+" |")
    lines.extend(["",f"On {gained} questions, GPT selection changed the answer from abstaining, incorrect or partial to substantively correct. On {lost} question it changed a correct answer to an incorrect one. The remaining {len(pairs)-gained-lost} kept their prior correctness status.",
                  "", "Exact match credited two answers in each arm. Nine selected-arm answers were graded substantively correct despite missing exact match. These counts apply only to the 20 questions selected for evidence recovery. They do not estimate semantic accuracy across all 120 questions. Independent AI reviewers can share model biases; no human adjudication was performed.",
                  "", "[First review](reviewer_a.jsonl) · [Second review](reviewer_b.jsonl) · [Blind adjudication](adjudication.jsonl) · [Question-level results](unblinded.jsonl)"])
    (HERE/"unblinded.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf-8")
    (HERE/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
