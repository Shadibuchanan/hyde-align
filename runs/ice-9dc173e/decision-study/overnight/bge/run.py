"""Run the frozen BGE replication on CPU and checkpoint each question atomically."""
import hashlib
import json
import os
import platform
from pathlib import Path
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer
from fetch import FILES, HERE, MODEL, PIN, digest

sys.path.insert(0, str(HERE.parent / "rerank"))
from rank import COHORTS, DATASETS, STUDY, jsonl, write
from score_support import compare

PROTOCOL = "03128f158753234679a850cbcb529eb300ccd0e0b87cf0c6adc1d4ef910bdcd0"


def main():
    assert digest(HERE/"protocol.md") == PROTOCOL
    for name,(length, sha) in FILES.items():
        path = HERE/"model"/Path(name).name
        assert path.stat().st_size == length and digest(path)==sha, name
    full = Tokenizer.from_file(str(HERE/"model/tokenizer.json"))
    full.no_truncation()
    full.no_padding()
    tokenizer = Tokenizer.from_file(str(HERE/"model/tokenizer.json"))
    tokenizer.enable_truncation(max_length=512, strategy="longest_first")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"),pad_token="<pad>")
    assert tokenizer.token_to_id("<pad>")==1
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    options.enable_cpu_mem_arena=False
    options.enable_mem_pattern=False
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session=ort.InferenceSession(str(HERE/"model/model.onnx"),options,providers=["CPUExecutionProvider"])
    assert {entry.name for entry in session.get_inputs()}=={"input_ids","attention_mask"}

    def predict(pairs):
        enc=tokenizer.encode_batch(pairs)
        ids=np.asarray([e.ids for e in enc],dtype=np.int64)
        mask=np.asarray([e.attention_mask for e in enc],dtype=np.int64)
        scores=session.run(None,dict(input_ids=ids,attention_mask=mask))[0]
        assert scores.shape==(len(pairs),1) and np.isfinite(scores).all()
        return scores[:,0].tolist(), mask.sum(axis=1).tolist()

    panda="what is panda?"
    fixture=[(panda,"hi"),(panda,"The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species endemic to China.")]
    sample,_=predict(fixture)
    assert sample[0]<sample[1]
    print(f"Model-card relevance check passed. Logits: {sample}",flush=True)
    checkpoint=HERE/"checkpoint"
    checkpoint.mkdir(exist_ok=True)
    traces=[]
    selections=[]
    hashes={}
    versions=dict(runtime=ort.__version__,tokenizers=tokenizers.__version__,numpy=np.__version__)
    config=dict(model=MODEL,pin=PIN,source_sha256=digest(Path(__file__)),protocol_sha256=PROTOCOL,
                versions=versions)
    for cohort,folder in COHORTS.items():
        root=STUDY/folder
        frozen=json.loads((root/"frozen.json").read_bytes())
        for ds in DATASETS:
            path=root/(ds+".jsonl")
            ds_hash=digest(path)
            hashes[f"{cohort}/{ds}"]=ds_hash
            assert ds_hash==json.loads((root/(ds+"-audit.json")).read_bytes())["sha256_output"]
            source=jsonl(path)
            assert [r["question_id"] for r in source]==frozen[ds]["selected_ids"] and len(source)==60
            for row in source:
                q=row["question_id"]
                ctx=row["context"]
                ids=[p["paragraph_id"] for p in ctx]
                assert len(set(ids))==len(ctx)==10 and ctx==sorted(ctx,key=lambda p:(-p["score"],p["idx"]))
                identity=dict(**config,cohort=cohort,dataset=ds,qid=q,source_input=ds_hash)
                key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
                record=checkpoint/(key+".json")
                if record.exists():
                    restored=json.loads(record.read_bytes())
                    assert restored["identity"]==identity
                    trace=restored["trace"]
                else:
                    pairs=[(row["question"],(p["title"]+"\n"+p["text"]).strip()) for p in ctx]
                    sizes=[len(e.ids) for e in full.encode_batch(pairs)]
                    scores=[None]*10
                    used=[None]*10
                    order=sorted(range(10),key=lambda i:sizes[i])
                    for start in range(0,10,2):
                        batch=order[start:start+2]
                        logits,lengths=predict([pairs[i] for i in batch])
                        for idx,logit,size in zip(batch,logits,lengths):
                            scores[idx],used[idx]=logit,size
                    indices=sorted(sorted(range(10),key=lambda i:(-scores[i],i))[:5])
                    trace=dict(cohort=cohort,dataset=ds,qid=q,indices=indices,paragraph_ids=ids,
                               selected_ids=[ids[i] for i in indices],logits=scores,input_tokens=sizes,tokens_used=used)
                    write(record,json.dumps(dict(identity=identity,trace=trace))+"\n")
                idx=trace["indices"]
                assert [trace[k] for k in ("cohort","dataset","qid")]==[cohort,ds,q]
                assert trace["paragraph_ids"]==ids and trace["selected_ids"]==[ids[i] for i in idx]
                assert len(trace["logits"])==len(trace["tokens_used"])==len(trace["input_tokens"])==10
                assert np.isfinite(trace["logits"]).all() and trace["tokens_used"]==[min(i,512) for i in trace["input_tokens"]]
                assert idx==sorted(sorted(range(10),key=lambda i:(-trace["logits"][i],i))[:5])
                traces.append(trace)
                selections.append({k:trace[k] for k in ("cohort","dataset","qid","indices")})
                if len(traces)%10==0:
                    print(f"Verified {len(traces)}/240 questions",flush=True)
    assert len({(r["dataset"], r["qid"]) for r in traces})==len(traces)==240
    for name,records in (("scores",traces),("selections",selections)):
        write(HERE/(name+".jsonl"),"".join(json.dumps(r)+"\n" for r in records))
    provenance=dict(**config,input_sha256=hashes,model_files=FILES,python=platform.python_version(),provider=session.get_providers(),
                    fixture_logits=sample,intra_threads=2,inter_threads=1,max_length=512,pair_batch_size=2,selection_sha256=digest(HERE/"selections.jsonl"),
                    scores_sha256=digest(HERE/"scores.jsonl"),scorer_sha256=digest(HERE.parent/"rerank/score_support.py"))
    write(HERE/"provenance.json",json.dumps(provenance,indent=2)+"\n")
    compare(HERE)
    print("BGE support scoring and per-question checks passed.",flush=True)


if __name__=="__main__":
    main()
