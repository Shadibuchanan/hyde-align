"""Freeze question order and the two sets of canonical evidence prompts."""
import json
from pathlib import Path
import sys

from assets import HERE, MODEL as LARGE, REV, SHA
CORE=HERE.parent/"second-reader"
sys.path.insert(0,str(CORE))
from experiment import ac, DATASETS, DEADLINE, persist, STUDY
from fetch import MODEL as SMALL, sha

PROTOCOL_SHA="c4172c7b7cc0b6a3c7125d3819a726fb52f7381d862d1508a35f6d3cc9354cd1"
WEIGHTS={"3B":LARGE,"1.5B":SMALL}
SALT="reader-size-v1/"


def freeze():
    assert sha(HERE/"protocol.md")==PROTOCOL_SHA
    config=json.loads((CORE/"protocol.json").read_bytes())
    code,scorer_hash=ac.canonical(HERE)
    assert config["scorer_hash"]==scorer_hash and config["schema"]==code["SCHEMA"]
    assert (config["seed"],config["max_tokens"],config["temperature"],config["weight_file"],config["deadline_utc"])==(9137,256,0,SMALL,DEADLINE)
    anchor={(r["dataset"],r["qid"]):r for r in ac.read(CORE/"tasks.jsonl") if r["cohort"]=="confirmation" and r["arm"]=="jev_map"}
    bge_folder=HERE.parent/"bge"
    bge={(r["dataset"],r["qid"]):r for r in ac.read(bge_folder/"selections.jsonl") if r["cohort"]=="confirmation"}
    bge_provenance=json.loads((bge_folder/"provenance.json").read_bytes())
    assert sha(bge_folder/"selections.jsonl")==bge_provenance["selection_sha256"] and bge_provenance["pin"]=="2cfc18c9415c912f9d8155881c133215df768a70"
    jev={(r["dataset"],r["question_id"]):r for r in ac.read(STUDY/"confirmation/results/decisions.jsonl")}
    assert anchor.keys()==bge.keys()==jev.keys() and len(anchor)==120
    cohorts={}
    hashes={}
    for ds in DATASETS:
        path=STUDY/"confirmation-inputs"/(ds+".jsonl")
        hashes[ds]=sha(path)
        assert config["input_hashes"][path.relative_to(STUDY).as_posix()]==hashes[ds]==bge_provenance["input_sha256"]["confirmation/"+ds]
        cohorts[ds]=sorted(ac.read(path),key=lambda r:ac.sha(SALT+ds+"/"+r["question_id"]))
        assert len(cohorts[ds])==60
    tasks=[]
    for rank in range(60):
        for ds in sorted(DATASETS,key=lambda ds:ac.sha(SALT+"dataset/"+str(rank)+"/"+ds)):
            r=cohorts[ds][rank]
            q=r["question_id"]
            ids=[p["paragraph_id"] for p in r["context"]]
            assert len(set(ids))==10 and set(ids)==set(jev[ds,q]["display_order"])
            sels=dict(jev=sorted(ids.index(pid) for pid in jev[ds,q]["selected_ids"]),bge=bge[ds,q]["indices"])
            for arm in sorted(sels,key=lambda a:ac.sha(SALT+"arm/"+ds+"/"+q+"/"+a)):
                indices=sels[arm]
                assert len(indices)==5 and indices==sorted(set(indices)) and min(indices)>=0 and max(indices)<10
                ps=[r["context"][i] for i in indices]
                prompt=code["PROMPTS"][ds].format(context=ac.context_bytes(ps),question=r["question"])
                task=dict(dataset=ds,qid=q,group=r["group"],rank=rank,block=rank//5,arm=arm,indices=indices,
                          paragraph_ids=[p["paragraph_id"] for p in ps],prompt_hash=ac.sha(prompt),prompt=prompt,refs=r["references"])
                if arm=="jev":
                    assert all(anchor[ds,q][k]==task[k] for k in ("indices","prompt_hash","paragraph_ids","group"))
                tasks.append(task)
    manifest=[{k:v for k,v in t.items() if k not in ("refs","prompt")} for t in tasks]
    pin=dict(protocol=PROTOCOL_SHA,model3B=dict(revision=REV,sha256=SHA,file=LARGE),base_protocol_sha=sha(CORE/"protocol.json"),
             base_tasks_sha=sha(CORE/"tasks.jsonl"),bge_selections_sha=sha(bge_folder/"selections.jsonl"),
             jev_decisions_sha=sha(STUDY/"confirmation/results/decisions.jsonl"),input_sha=hashes,
             manifest_sha=ac.digest(manifest),unique_prompts_per_model=len({t["prompt_hash"] for t in tasks}),scorer_sha=scorer_hash)
    if (HERE/"frozen.json").exists():
        assert json.loads((HERE/"frozen.json").read_bytes())==pin and ac.read(HERE/"tasks.jsonl")==manifest
    else:
        persist(HERE/"tasks.jsonl",manifest)
        persist(HERE/"frozen.json",pin)
    return tasks,config,code


if __name__=="__main__":
    freeze()
