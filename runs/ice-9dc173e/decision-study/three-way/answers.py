"""Join real Jev decisions to the frozen Gemma experiment and run only new prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "dev-reader"
ARCHIVE = DEV / "7431973"
sys.path.insert(0,str(DEV))
from reader import ac, prepare, TRAIN
from score import bootstrap


def inputs(paths, check):
    original, configs, hashes, examples = prepare()
    if hashes != json.loads((ARCHIVE/"provenance.json").read_bytes())["input_sha256"]:
        raise ValueError("Archived reader input hashes changed")
    raw = ARCHIVE/"responses.jsonl"
    if ac.sha(raw.read_bytes()) != json.loads((ARCHIVE/"complete.json").read_bytes())["responses_sha256"]:
        raise ValueError("Archived completions changed")
    cache = {TRAIN["request_key"](r):r for r in ac.read(raw)}
    assert len(cache) == 228 and cache.keys() == original.keys()
    decisions = [r for p in paths for r in ac.read(p)]
    assert len(decisions) == 120
    plans = {}
    for d in decisions:
        ds,q = d["dataset"],d["question_id"]
        if not check and d["model"] != "jev-1.14.0":
            raise ValueError("Expected pinned Jev decisions")
        row = examples[ds,q]
        chosen = set(d["selected_ids"])
        five = [p for p in row["context"] if p["paragraph_id"] in chosen]
        assert len(five) == len(chosen) == len(d["selected_ids"]) == 5
        context = ac.context_bytes(five)
        prompt = configs[ds]["prompt"].format(question=row["question"], context=context)
        key = ds,q,ac.sha(prompt)
        task = dict(dataset=ds, question_id=q, prompt_sha256=key[2], prompt=prompt,
                    context_sha256=ac.sha(context), arms=["jev"], paragraph_ids=[p["paragraph_id"] for p in five])
        if key in cache:
            assert task["context_sha256"]==cache[key]["context_sha256"] and task["paragraph_ids"]==cache[key]["paragraph_ids"]
        plans[key]=task
    assert len(plans)==120 and {(ds,q) for ds,q,_ in plans}==examples.keys()
    return plans,cache,configs,examples


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--decisions",nargs="+",required=True,type=Path)
    ap.add_argument("--check-cache",action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--out",type=Path,default=HERE/"reader-results")
    args=ap.parse_args()
    plans,cache,configs,examples=inputs(args.decisions,args.check_cache)
    cached=sum(k in cache for k in plans)
    print(f"Matched {cached}/120 frozen prompts. {120-cached} additional Gemma answers required.",flush=True)
    if args.check_cache:
        return
    args.out.mkdir(parents=True,exist_ok=True)
    state={str(p.name)+":"+ac.sha(p.read_bytes()) for p in args.decisions}
    meta=args.out/"decision_hashes.json"
    if meta.exists():
        assert json.loads(meta.read_text())==sorted(state)
    else:
        meta.write_text(json.dumps(sorted(state)))
    path=args.out/"new_completions.jsonl"
    previous=ac.read(path) if path.exists() else []
    for r in previous:
        k=TRAIN["request_key"](r)
        assert k in plans and k not in cache and plans[k]["paragraph_ids"]==r["paragraph_ids"]
        cache[k]=r
    needed=[v for k,v in plans.items() if k not in cache]
    if needed:
        if not args.url or not args.url.startswith("http://127.0.0.1:"):
            raise ValueError("A local pinned Gemma endpoint is required for new prompts")
        assert ac.api(args.url+"/version")["version"] == configs["musique"]["vllm_version"]
        assert configs["musique"]["model"] in {m["id"] for m in ac.api(args.url+"/v1/models")["data"]}
        with path.open("a",encoding="utf-8") as out, ThreadPoolExecutor(6) as executor:
            for r in executor.map(lambda t:TRAIN["generate"](t,configs[t["dataset"]],args.url),needed):
                out.write(json.dumps(r)+"\n")
                out.flush()
                cache[TRAIN["request_key"](r)]=r
    code,_=ac.canonical(HERE)
    scores={(r["dataset"],r["question_id"]):r for r in ac.read(ARCHIVE/"per_question.jsonl")}
    for k,task in plans.items():
        ds,q,_=k
        result=cache[k]
        assert result["context_sha256"]==task["context_sha256"] and result["paragraph_ids"]==task["paragraph_ids"]
        choice=result["completion"]["choices"][0]
        assert result["completion"]["model"]==configs[ds]["model"] and choice["finish_reason"] in ("length","stop")
        obj,invalid=ac.parse_output(choice["message"]["content"])
        prediction="" if obj["insufficient"] else obj["answer"]
        row=examples[ds,q]
        indices={p["idx"] for p in row["context"] if p["paragraph_id"] in task["paragraph_ids"]}
        scores[ds,q]["jev"]=dict(**ac.score(prediction,row["references"],code), prediction=prediction,
                                  invalid_json=invalid,insufficient=obj["insufficient"],
                                  complete_evidence=any(set(s)<=indices for s in row["gold_sets"]),
                                  paragraph_ids=task["paragraph_ids"],prompt_sha256=k[-1])
    summary={"reused_archived_prompts":cached,"new_gemma_prompts":120-cached,"datasets":{}}
    for ds in ("musique","qasper"):
        rows=[r for (name,q),r in sorted(scores.items()) if name==ds]
        assert len(rows)==60
        weights=bootstrap(rows)
        arms={a:{m:float(np.mean([r[a][m] for r in rows])) for m in ("exact_match","f1","complete_evidence","insufficient")}
              for a in ("first_five","panel_five","jev")}
        paired={}
        for a in ("first_five","panel_five"):
            paired[a]={}
            for metric in ("f1","complete_evidence","exact_match"):
                delta=np.array([float(r["jev"][metric])-float(r[a][metric]) for r in rows])
                paired[a][metric]=dict(delta=float(np.mean(delta)),ci95=np.quantile(weights@delta,[.025,.975]).tolist())
        summary["datasets"][ds]=dict(arms=arms,jev_minus=paired)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (args.out/"per_question.jsonl").write_text("".join(json.dumps(r)+"\n" for _,r in sorted(scores.items())))


if __name__=="__main__":
    main()
