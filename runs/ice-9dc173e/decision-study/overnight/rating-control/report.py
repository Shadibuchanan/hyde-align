"""Recompute paired outcomes, alternate tie breaks and uniform cut-tie evidence."""
from collections import Counter
from itertools import combinations
import json
from statistics import mean

from ratings import HERE,ROOT,rows,save,sha,parse,rotation
from score import metrics,receipts,verified


def decode(task,rating):
    displayed=task["displayed_positions"]
    if rating is None:
        return list(range(5)),list(range(5)),[list(range(5))]
    scores=dict(zip(displayed,rating))
    by_rank=sorted(scores,key=lambda i:(-scores[i],i))
    by_label=sorted(displayed,key=lambda i:-scores[i])
    cut=scores[by_rank[4]]
    above=[i for i in scores if scores[i]>cut]
    tied=[i for i in scores if scores[i]==cut]
    sets=[sorted(above+list(c)) for c in combinations(tied,5-len(above))]
    return sorted(by_rank[:5]),sorted(by_label[:5]),sets


def observe(task,saved,row,joint):
    assert task["body_sha256"]==saved["body_sha256"]
    rating=parse(saved["receipt"]);assert saved["ratings"]==rating
    rank,display,sets=decode(task,rating)
    t=dict(task, body_sha256=task["joint_sha256"])
    joint_labels,joint_indices=verified(t,joint)
    assert joint_labels
    label=lambda ids:sorted(task["displayed_positions"].index(i)+1 for i in ids)
    mapping=dict(rating_rank=rank,rating_display=display,joint=joint_indices,retrieval=list(range(5)))
    res={k:metrics(row,v) for k,v in mapping.items()}
    candidates=[metrics(row,v) for v in sets]
    res["uniform_cut_tie"]={k:mean(m[k] for m in candidates) for k in ("complete","recall")}
    ids={k:sorted(row["context"][i]["paragraph_id"] for i in v) for k,v in mapping.items()}
    labels={k:label(v) for k,v in mapping.items()}
    return dict(ratings=rating,invalid=rating is None,cut_tie=len(sets)>1,all_tied=rating is not None and len(set(rating))==1,
        n_equivalent=len(sets),rank_equals_retrieval=rank==list(range(5)),tiebreak_changes=rank!=display,
        rank_equals_joint=rank==joint_indices,display_equals_joint=display==joint_indices,
        paragraph_ids=ids,indices=mapping,labels=labels,metrics=res,ratings_hash=task["body_sha256"],joint_hash=task["joint_sha256"])


ARMS=("rating_rank","rating_display","joint","retrieval","uniform_cut_tie")
def summarize(pairs):
    if not pairs:return {}
    stats={}
    for o in ("original","rotated"):
        responses=[p[o] for p in pairs]
        stats[o]={k:sum(bool(x[k]) for x in responses) for k in ("invalid","cut_tie","all_tied","rank_equals_retrieval",
            "tiebreak_changes","rank_equals_joint","display_equals_joint")}
        stats[o]["all_tied_and_rank_equals_retrieval"]=sum(x["all_tied"] and x["rank_equals_retrieval"] for x in responses)
        stats[o]["cut_tie_and_rank_equals_retrieval"]=sum(x["cut_tie"] and x["rank_equals_retrieval"] for x in responses)
        stats[o]["constant_vector_by_score"]={str(k):sum(x["all_tied"] and x["ratings"][0]==k for x in responses) for k in range(4)}
        stats[o]["metrics"]={a:dict(complete=sum(x["metrics"][a]["complete"] for x in responses),
            mean_recall=mean(x["metrics"][a]["recall"] for x in responses)) for a in ARMS}
        stats[o]["joint_paragraph_overlap"]={a:sum(len(set(x["paragraph_ids"][a])&set(x["paragraph_ids"]["joint"])) for x in responses)
            for a in ("rating_rank","rating_display")}
    stats["stability"]={a:{} for a in ("rating_rank","rating_display","joint","retrieval")}
    for a,st in stats["stability"].items():
        for k in ("paragraph_ids","labels"):
            overlaps=[len(set(p["original"][k][a])&set(p["rotated"][k][a])) for p in pairs]
            st[k]=sum(overlaps);st[k+"_identical"]=overlaps.count(5)
    score_checks=dict(valid_pairs=0,same_paragraph_rating_agreements=0,same_numeric_label_rating_agreements=0,
                      identical_vectors_by_paragraph=0,identical_vectors_by_numeric_label=0)
    for p in pairs:
        x,y=p["original"]["ratings"],p["rotated"]["ratings"]
        if x is None or y is None:continue
        assert len(x)==len(y)==10
        restored=y[5:]+y[:5]
        score_checks["valid_pairs"]+=1
        score_checks["same_paragraph_rating_agreements"]+=sum(a==b for a,b in zip(x,restored))
        score_checks["same_numeric_label_rating_agreements"]+=sum(a==b for a,b in zip(x,y))
        score_checks["identical_vectors_by_paragraph"]+=x==restored
        score_checks["identical_vectors_by_numeric_label"]+=x==y
    stats["raw_score_stability"]=score_checks
    return stats


def report(tasks,phase):
    data=receipts(HERE/"checkpoint.sqlite3",HERE/"frozen.json")
    observed=len(data)
    assert set(data)=={t["body_sha256"] for t in tasks[:observed]}
    joint={}
    for folder,file in (("local-selector","checkpoint.sqlite3"),("display-control","rotation.sqlite3")):
        joint.update(receipts(ROOT/folder/file,ROOT/folder/"frozen.json"))
    cases={}
    for c,folder in (("dev","validation"),("confirmation","confirmation-inputs")):
        for ds in ("musique","qasper"):
            cases.update({(c,ds,r["question_id"]):r for r in rows(ROOT.parent/folder/(ds+".jsonl"))})
    per={}
    for t in tasks[:observed]:
        key=tuple(t[k] for k in ("cohort","dataset","qid"))
        if key not in per:
            per[key]=dict(zip(("cohort","dataset","qid"),key))
        per[key][t["order"]]=observe(t,data[t["body_sha256"]],cases[key],joint[t["joint_sha256"]])
    paired=list(per.values())[:observed//8*4]
    agg=summarize(paired)
    by_group={c+"/"+ds:summarize([p for p in paired if (p["cohort"],p["dataset"])==(c,ds)])
              for c in ("dev","confirmation") for ds in ("qasper","musique")}
    counts=Counter((t["cohort"],t["dataset"]) for t in tasks[observed:])
    out=dict(status=phase,physical_receipts=observed,physical_target=64,balanced_questions=len(paired),balanced_rounds=len(paired)//4,
             missing_receipts=len(tasks)-observed,unpaired_or_unbalanced_receipts=observed-2*len(paired),frozen_sha256=sha(HERE/"frozen.json"),
             missing_by_stratum={"/".join(k):v for k,v in counts.items()},pooled=agg,by_stratum=by_group)
    save(HERE/"per-question.jsonl",list(per.values()));save(HERE/"summary.json",out)
    lines=["# Per-paragraph usefulness ratings under relabeling","",
        f"{observed}/64 raw rating responses, {len(paired)}/32 questions in complete four-stratum rounds, {out['unpaired_or_unbalanced_receipts']} additional responses. Status {phase}.",
        "", "Every question has the same ten paragraphs in two orders. The joint-enum decisions are from the preregistered rotation. This follow-up reuses those questions.",""]
    if paired:
        lines+=["| Method | Complete, original | Complete, rotated | Recall, original | Recall, rotated |",
                "| --- | ---: | ---: | ---: | ---: |"]
        names={"rating_rank":"Ratings, retrieval-rank ties","rating_display":"Ratings, display-label ties","joint":"Joint enum",
               "retrieval":"First five retrieval ranks","uniform_cut_tie":"Ratings, uniform cut-tie expectation"}
        for a in ARMS:
            x,y=(agg[o]["metrics"][a] for o in ("original","rotated"))
            lines.append(f"| {names[a]} | {x['complete']:.2f} | {y['complete']:.2f} | {x['mean_recall']:.1%} | {y['mean_recall']:.1%} |")
        slots=5*len(paired)
        lines+=["","| Method | Same paragraph slots | Same numeric label slots | Identical paragraph sets |","| --- | ---: | ---: | ---: |"]
        for a,v in agg["stability"].items():
            lines.append(f"| {names[a]} | {v['paragraph_ids']}/{slots} | {v['labels']}/{slots} | {v['paragraph_ids_identical']}/{len(paired)} |")
        lines+=["","| Diagnostic | Original | Rotated |","| --- | ---: | ---: |"]
        for k,label in (("invalid","Invalid ratings"),("cut_tie","Tie across fifth and sixth"),("all_tied","All ten ratings identical"),
                         ("rank_equals_retrieval","Retrieval-tiebroken result equals first five"),("cut_tie_and_rank_equals_retrieval","First five with a tied boundary"),
                         ("tiebreak_changes","Changing the tie rule changes the paragraph set"),("rank_equals_joint","Retrieval-tiebroken result equals joint enum")):
            lines.append(f"| {label} | {agg['original'][k]} | {agg['rotated'][k]} |")
        counts=[sum(agg[o]["constant_vector_by_score"][str(k)] for o in ("original","rotated")) for k in range(4)]
        lines+=["",f"Across both displays, constant vectors contained ten zeroes on {counts[0]} requests, ten ones on {counts[1]}, ten twos on {counts[2]}, and ten threes on {counts[3]}."]
        lines+=["","The retrieval-rank tie rule can recover first-five performance from an uninformative response. The uniform expectation averages all equally rated completions of the fifth-place tie. Evidence uses the best matching annotated set; no new reader answers were generated."]
    temp=HERE/"results.md.tmp";temp.write_text("\n".join(lines)+"\n",encoding="utf-8");temp.replace(HERE/"results.md")
